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

//! The ultra levels, a port of Go's `encode_ultra.go`: the parser of `Level::Ultra` and
//! `Level::UltraSimd`, and the classic blocks of `Level::Ultra`, also after the content of a
//! dictionary, and of type 5 with its phrase book, whose entries are edges of the dynamic
//! program. The SIMD blocks are in `simd/parse_ultra.rs`.
//!
//! They parse like zstd's btultra2 (`zstd_opt.c`): a binary tree finds the matches at a position,
//! and a forward dynamic program over segments of up to OPT_NUM bytes picks the cheapest path
//! through them. Classic blocks have exact byte costs. SIMD blocks are priced by adaptive
//! statistics of their streams.

use std::cell::Cell;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use super::Sink;
use super::emit::{
    emit_copy, emit_copy_lits2, emit_copy_lits3, emit_literal, emit_literal_size_n, emit_repeat,
    encode_copy2,
};
use super::encode_phrase::{emit_entry, emit_repeat_t5, entry_cost};
use super::format::{
    COPY2_LIT_MAX_LEN, MAX_COPY1_OFFSET, MAX_COPY2_LITS, MAX_COPY2_OFFSET, MAX_COPY3_LITS,
    MAX_COPY3_OFFSET, MIN_COPY2_OFFSET, MIN_COPY3_OFFSET,
};
use super::load_store::{load32, load64};
use super::simd::opts::NEAR_OFF;
use super::simd::{ENT_CODE, ENT_TOKS, ESC, LL, MAX_LEN, MAX_LONG, OFFC, TOK};
use crate::dict::PhraseChains;
use crate::{Dict, Level};

const OPT_NUM: usize = 4096;
pub(super) const MAX_PRICE: i32 = 1 << 30;
/// The price of a byte: prices are in 1/256 bits.
const BYTE: isize = 8 << 8;
/// The depth of a tree search. 32 is 3-5% faster for 0.2% larger output.
const COMPARES: usize = 64;
/// A longer match is committed at once. The dynamic program only prices matches up to this length.
const SUFFICIENT: usize = 256;
/// The input after which the SIMD statistics are scaled down, so prices follow the data.
const RESCALE: usize = 1 << 18;
/// The largest SIMD block that prices its operations as stored streams.
pub(super) const STORED_MAX: usize = 2 << 10;
/// The bits of the operation streams, TOK to ESC.
const ALL_STORED: u8 = 1 << TOK | 1 << LL | 1 << OFFC | 1 << ESC;
/// The window of new SIMD offsets of 3 bytes: farther, the offset costs about as much as the
/// literals.
const WIN3: usize = 64 << 10;
const HASH3_BITS: u32 = 17;
/// The decode cost of a SIMD operation, in 1/256 bits on top of zstd's 51. Without it, short
/// matches and 1-byte repeats that each save a fraction of a bit add operations that slow
/// decoding.
pub(super) const OP_COST: isize = 512 - 51;

/// A match of len bytes at offset off.
#[derive(Clone, Copy)]
pub(super) struct Match {
    pub(super) off: usize,
    pub(super) len: usize,
}

/// The flag of the offsets of [`Seq`] and [`Opt`] that are entries of the phrase book: an entry
/// idx is `ENTRY | idx`. Go's negative offsets.
pub(super) const ENTRY: u32 = 1 << 31;

/// An entry of the phrase book that matches at a position: its number and length.
#[derive(Clone, Copy)]
struct Ent {
    idx: u32,
    len: u32,
}

/// ll literals, then a match of ml bytes at off, or entry `off & !ENTRY` of ml bytes. u32 halves
/// the memory of a block's sequences.
#[derive(Clone, Copy)]
pub(super) struct Seq {
    pub(super) ll: u32,
    pub(super) off: u32,
    pub(super) ml: u32,
}

/// The cheapest path found to a position: a match of mlen bytes at off, then litlen literals.
/// rep is the repeat offset after it.
#[derive(Clone, Copy, Default)]
pub(super) struct Opt {
    pub(super) price: i32,
    pub(super) off: u32,
    pub(super) mlen: u32,
    pub(super) litlen: u32,
    pub(super) rep: u32,
}

/// zstd's optState_t for the SIMD streams: frequencies, and prices in 1/256 bits. The tokens have
/// the values of blocks of type 4. Entry tokens keep a count of 0 until the block takes them, so a
/// block without entries prices as one of type 2.
#[derive(Clone, Copy)]
pub(super) struct Stats {
    lit: [u32; 256],
    pub(super) tok: [u32; ENT_TOKS],
    pub(super) ll: [u32; 34],
    pub(super) off: [u32; 176],
    pub(super) esc: [u32; 256],
    lit_sum: u32,
    tok_sum: u32,
    ll_sum: u32,
    off_sum: u32,
    esc_sum: u32,
    /// A bit for each operation stream that is stored, at 8 bits a value, by its TOK to ESC.
    pub(super) stored: u8,
    // A price is the base of its stream less the weight of its value: the weights of the sums and
    // the counts, or BYTE and 0 in a stored stream. update keeps the weights, so a sequence doesn't
    // weigh every value again.
    lit_w: [i32; 256],
    tok_w: [i32; ENT_TOKS],
    ll_w: [i32; 34],
    off_w: [i32; 176],
    esc_w: [i32; 256],
    lit_b: i32,
    tok_b: i32,
    ll_b: i32,
    off_b: i32,
    esc_b: i32,
    /// The Parser's max_op, so update counts the operations as the emitters write them with
    /// max_length.
    pub(super) max_op: usize,
}

/// Go's `ultraParser`.
pub(super) struct Parser {
    pub(super) simd: bool,
    pub(super) min_rep: usize,
    /// short adds new offsets of 3 bytes, found by hash3, and prices each operation op_cost more.
    pub(super) short: bool,
    pub(super) op_cost: isize,
    /// The largest offset, which sizes the tree.
    pub(super) max_off: usize,
    /// The largest offset get_all returns (limit_back_ref). The tree keeps max_off, which a
    /// dictionary's snapshot sizes.
    pub(super) limit: usize,
    /// relax_simd prices no match below min_match, or min_rep_opt at the repeat offset, nor those
    /// of too_short with min_near (min_match).
    pub(super) min_match: usize,
    pub(super) min_rep_opt: usize,
    pub(super) min_near: bool,
    /// The longest operation with max_length, or 0. Splits (split_long) are priced as escapes:
    /// pricing their operations made blocks larger, but no faster.
    pub(super) max_op: usize,

    // The tree: hash heads, and two children per position, as positions+1 so 0 is none.
    // Position p has the children bt[2*(p&bt_mask)] and bt[2*(p&bt_mask)+1], so max_off must not
    // exceed bt_mask.
    hash_bits: u32,
    hash: Vec<u32>,
    bt: Vec<u32>,
    bt_mask: usize,
    next: usize,
    /// The last position+1 of each hash of 3 bytes, of the positions before next3.
    hash3: Vec<u32>,
    hash3_bits: u32,
    next3: usize,

    pub(super) opt: Box<[Opt; OPT_NUM + 16]>,
    /// The matches get_all found.
    pub(super) ms: Vec<Match>,
    /// The entries ent_all found.
    es: Vec<Ent>,
    pub(super) seqs: Vec<Seq>,
    tmp: Vec<Seq>,
    pub(super) st: Stats,
}

/// The largest block after which a thread keeps its parser, and LevelUltraSIMD's buffer of the
/// samples and the fallback, for its next block. Unlike Go's pools, which the garbage collector
/// empties, a thread would keep them until it exits: after an 8 MiB block, a tree of 32 MiB
/// (classic) or 64 MiB (SIMD). Allocating the tables again takes 2-3 ms for a 2 MiB block and
/// 3-9 ms for an 8 MiB one, up to 1% of encoding it.
pub(super) const KEEP_MAX: usize = 1 << 20;

thread_local! {
    /// Go's `ultraPool`, for blocks of up to KEEP_MAX bytes.
    static PARSERS: Cell<Option<Box<Parser>>> = const { Cell::new(None) };
}

/// Returns the thread's parser.
pub(super) fn get() -> Box<Parser> {
    PARSERS.take().unwrap_or_else(Parser::new)
}

/// Returns u, which parsed a block of n bytes, to the thread, if n is at most KEEP_MAX.
pub(super) fn put(u: Box<Parser>, n: usize) {
    if n <= KEEP_MAX {
        PARSERS.set(Some(u));
    }
}

/// Encodes src as `encode_l3::encode_block` does, and shares its assumptions, except that src
/// may be short: the encoders of streams get the last block of any size. Go's `encodeBlockUltra`.
pub(super) fn encode_block(dst: &mut [u8], src: &[u8]) -> usize {
    classic::<()>(dst, src, None).0
}

/// Encodes the block after the content in buf, as a block of type 5 if d has a phrase book, and
/// reports whether it has entries, which S gets with the copies. Go's `(d *Dict)
/// encodeBlockUltra`.
pub(super) fn encode_dict<S: Sink>(dst: &mut [u8], buf: &[u8], d: &Dict) -> (usize, bool) {
    classic::<S>(dst, buf, Some(d))
}

/// Encodes src, or with a dictionary d the block after its content in src, as a block of type 5
/// if d has a phrase book, and reports whether it has entries, which S gets with the copies.
/// Go's `ultraClassic`.
fn classic<S: Sink>(dst: &mut [u8], src: &[u8], d: Option<&Dict>) -> (usize, bool) {
    let mut u = get();
    // Offsets are below src.len(), which sizes the tree.
    (u.simd, u.min_rep) = (false, 3);
    u.max_off = src.len().saturating_sub(1).min(MAX_COPY3_OFFSET);
    (u.short, u.op_cost) = (false, 0);
    // The options of a SIMD parse of the thread's parser don't apply.
    (u.limit, u.min_match, u.min_rep_opt) = (usize::MAX, 0, 0);
    (u.max_op, u.min_near) = (0, false);
    let (mut s0, mut r0, mut snap, mut ph) = (0, 1, (None, false), None);
    if let Some(d) = d {
        (s0, r0) = (d.content_size(), d.repeat());
        snap = d.ultra_snap(Level::Ultra, src);
        ph = d.phrases().map(|p| p.chains());
    }
    u.parse(src, s0, r0, snap, ph);
    let r = match ph {
        Some(_) => emit_classic::<S, true>(dst, src, &u.seqs, s0, r0),
        None => emit_classic::<S, false>(dst, src, &u.seqs, s0, r0),
    };
    put(u, src.len());
    r
}

/// The tree of the content of a dictionary as `parse` inserts it, with heads of some bits. Go's
/// `ultraSnap`.
pub(crate) struct Snap {
    hash: Box<[u32]>,
    /// The nodes of the positions before next.
    bt: Box<[u32]>,
    next: usize,
    /// Copies of hash, which blocks of setup F borrow.
    heads: Mutex<Vec<Vec<u32>>>,
    /// How many idle heads the pool keeps: the dictionary's limit.
    keep: Arc<AtomicUsize>,
}

impl Snap {
    /// Inserts content into a tree of heads of hash_bits bits. The last 3 positions of the
    /// content hash bytes of the block, so each block inserts them.
    pub(crate) fn new(content: &[u8], hash_bits: u32, keep: Arc<AtomicUsize>) -> Snap {
        let n = content.len();
        let mut u = Parser::new();
        (u.hash_bits, u.max_off, u.bt_mask) = (hash_bits, n, (1 << bit_len(n)) - 1);
        (u.hash, u.bt) = (vec![0; 1 << hash_bits], vec![0; 2 * (u.bt_mask + 1)]);
        while u.next + 3 < n {
            u.next += u.insert(content, u.next, n);
        }
        u.bt.truncate(2 * u.next);
        Snap {
            hash: u.hash.into(),
            bt: u.bt.into(),
            next: u.next,
            heads: Mutex::default(),
            keep,
        }
    }

    /// Makes hash a copy of the heads of s from its pool, and returns the heads it had for
    /// [`Snap::give`]. The nodes of the tree are still copied: a block rewrites the children of
    /// the nodes it passes.
    fn lend(&self, hash: &mut Vec<u32>) -> Vec<u32> {
        let h = self.lock().pop().unwrap_or_else(|| self.hash.to_vec());
        std::mem::replace(hash, h)
    }

    /// Restores the heads that u worked in to those of s at the positions of src from the end of
    /// s up to end, the only ones it inserted, and returns them to the pool, giving u its own
    /// heads back.
    fn give(&self, u: &mut Parser, own: Vec<u32>, src: &[u8], end: usize) {
        for p in self.next..end {
            // SAFETY: end + 4 <= src.len().
            let x = unsafe { u.h4(src, p) };
            u.hash[x] = self.hash[x];
        }
        let h = std::mem::replace(&mut u.hash, own);
        crate::dict::encode::pool_put(&self.heads, h, &self.keep);
    }

    /// Drops the idle heads beyond n.
    pub(crate) fn trim(&self, n: usize) {
        self.lock().truncate(n);
    }

    /// The number of idle heads in the pool.
    #[cfg(test)]
    pub(crate) fn idle(&self) -> usize {
        self.lock().len()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Vec<u32>>> {
        self.heads.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Reports whether the heads in the pool are those of the snapshot.
    #[cfg(test)]
    pub(crate) fn heads_as_snapshot(&self) -> bool {
        self.lock().iter().all(|h| **h == *self.hash)
    }
}

/// Returns the bits of the tree heads for a block of n bytes. The tree sorts the positions of a
/// hash by their bytes, so collisions hardly matter: 2^20 heads for 8 MiB matches 2^22 within
/// 0.001%, and is faster.
pub(crate) fn hash_bits(n: usize) -> u32 {
    bit_len(n.wrapping_sub(1)).clamp(12, 20)
}

/// Returns how many bytes match at src[a..] and src[b..], b < a, not counting past end.
#[inline(always)]
fn count(src: &[u8], a: usize, b: usize, end: usize) -> usize {
    debug_assert!(b < a && end <= src.len());
    let mut n = 0;
    while a + n + 8 <= end {
        // SAFETY: b + n < a + n, and a + n + 8 <= end <= src.len().
        let d = unsafe { load64(src, a + n) ^ load64(src, b + n) };
        if d != 0 {
            return n + (d.trailing_zeros() >> 3) as usize;
        }
        n += 8;
    }
    while a + n < end && src[a + n] == src[b + n] {
        n += 1;
    }
    n
}

/// Returns the number of bits of x.
fn bit_len(x: usize) -> u32 {
    usize::BITS - x.leading_zeros()
}

impl Parser {
    pub(super) fn new() -> Box<Parser> {
        Box::new(Parser {
            simd: false,
            min_rep: 0,
            short: false,
            op_cost: 0,
            max_off: 0,
            limit: usize::MAX,
            min_match: 0,
            min_rep_opt: 0,
            min_near: false,
            max_op: 0,
            hash_bits: 0,
            hash: Vec::new(),
            bt: Vec::new(),
            bt_mask: 0,
            next: 0,
            hash3: Vec::new(),
            hash3_bits: 0,
            next3: 0,
            // Box::new would build it on the stack first.
            opt: match vec![Opt::default(); OPT_NUM + 16]
                .into_boxed_slice()
                .try_into()
            {
                Ok(b) => b,
                Err(_) => unreachable!("the vector has OPT_NUM + 16 elements"),
            },
            ms: Vec::new(),
            es: Vec::new(),
            seqs: Vec::new(),
            tmp: Vec::new(),
            st: Stats::new(),
        })
    }

    /// # Safety
    /// `p + 4 <= src.len()` must hold.
    #[inline(always)]
    unsafe fn h4(&self, src: &[u8], p: usize) -> usize {
        // SAFETY: by the caller.
        let v = unsafe { load32(src, p) };
        (v.wrapping_mul(2654435761) >> (32 - self.hash_bits)) as usize
    }

    /// # Safety
    /// `p + 4 <= src.len()` must hold.
    #[inline(always)]
    unsafe fn h3(&self, src: &[u8], p: usize) -> usize {
        // SAFETY: by the caller.
        let v = unsafe { load32(src, p) };
        ((v << 8).wrapping_mul(506832829) >> (32 - self.hash3_bits)) as usize
    }

    /// Adds the positions before cur to hash3, and returns the last of them with the 3 bytes at
    /// cur, plus 1, or 0. cur + 4 <= src.len() must hold.
    fn find3(&mut self, src: &[u8], cur: usize) -> usize {
        debug_assert!(cur + 4 <= src.len());
        while self.next3 < cur {
            // SAFETY: next3 < cur.
            let h = unsafe { self.h3(src, self.next3) };
            self.hash3[h] = (self.next3 + 1) as u32;
            self.next3 += 1;
        }
        // SAFETY: by the caller.
        self.hash3[unsafe { self.h3(src, cur) }] as usize
    }

    /// ZSTD_insertBt1. It returns how many positions to advance. cur < end <= src.len() and
    /// cur + 4 <= src.len() must hold: the content of a dictionary goes in up to its end.
    fn insert(&mut self, src: &[u8], cur: usize, end: usize) -> usize {
        debug_assert!(cur < end && end <= src.len() && cur + 4 <= src.len());
        let mask = self.bt_mask;
        // SAFETY: cur + 4 <= src.len().
        let h = unsafe { self.h4(src, cur) };
        // Candidates are positions+1, and must be at least low+1.
        let mut m = self.hash[h] as usize;
        self.hash[h] = (cur + 1) as u32;
        let low = cur.saturating_sub(self.max_off);
        let (mut sp, mut lp) = (2 * (cur & mask), 2 * (cur & mask) + 1);
        let (mut cs, mut cl) = (0, 0);
        let (mut best, mut end_idx) = (8, cur + 9);
        let bt = &mut self.bt;
        let mut n = COMPARES;
        while n > 0 && m > low {
            let mi = m - 1;
            let mut ml = cs.min(cl);
            ml += count(src, cur + ml, mi + ml, end);
            if ml > best {
                best = ml;
                if ml > end_idx - mi {
                    end_idx = mi + ml;
                }
            }
            if cur + ml == end {
                break;
            }
            if src[mi + ml] < src[cur + ml] {
                bt[sp] = m as u32;
                cs = ml;
                sp = 2 * (mi & mask) + 1;
                m = bt[sp] as usize;
            } else {
                bt[lp] = m as u32;
                cl = ml;
                lp = 2 * (mi & mask);
                m = bt[lp] as usize;
            }
            n -= 1;
        }
        (bt[sp], bt[lp]) = (0, 0);
        let mut skip = 0;
        if best > 384 {
            skip = (best - 384).min(192);
        }
        skip.max(end_idx - (cur + 8))
    }

    /// ZSTD_btGetAllMatches with one repeat offset, rep, or none if 0. It sets ms to matches of
    /// increasing length, each with the smallest offset found for its length, and returns how
    /// many. cur + 9 <= end <= src.len() must hold.
    // Not inlined into the instances of parse_ops, as it wasn't into parse before them.
    #[inline(never)]
    fn get_all(&mut self, src: &[u8], cur: usize, end: usize, rep: usize) -> usize {
        self.ms.clear();
        if cur < self.next {
            return 0;
        }
        while self.next < cur {
            self.next += self.insert(src, self.next, end);
        }
        self.next = cur;
        let mut best = 3;
        if rep > 0 && rep <= cur.min(self.limit) {
            let l = count(src, cur, cur - rep, end);
            if l >= self.min_rep {
                self.ms.push(Match { off: rep, len: l });
                best = best.max(l);
                if l > SUFFICIENT || cur + l == end {
                    return self.ms.len();
                }
            }
        }
        if self.short && (self.ms.is_empty() || self.ms[0].len < 3) {
            // The last 3 bytes like these, as zstd's hash3; the tree then only adds longer
            // matches.
            let m = self.find3(src, cur);
            if m > 0 && cur - (m - 1) <= WIN3.min(self.limit) {
                let l = count(src, cur, m - 1, end);
                if l >= 3 {
                    self.ms.push(Match {
                        off: cur - (m - 1),
                        len: l,
                    });
                    best = best.max(l);
                    // The tree stops at the end only for longer matches.
                    if l > SUFFICIENT || cur + l == end {
                        return self.ms.len();
                    }
                }
            }
        }
        let mask = self.bt_mask;
        let low = cur.saturating_sub(self.max_off.min(self.limit));
        // SAFETY: cur + 4 <= src.len().
        let h = unsafe { self.h4(src, cur) };
        let mut m = self.hash[h] as usize;
        self.hash[h] = (cur + 1) as u32;
        let (mut sp, mut lp) = (2 * (cur & mask), 2 * (cur & mask) + 1);
        let (mut cs, mut cl) = (0, 0);
        let mut end_idx = cur + 9;
        let bt = &mut self.bt;
        let mut n = COMPARES;
        while n > 0 && m > low {
            let mi = m - 1;
            let mut ml = cs.min(cl);
            ml += count(src, cur + ml, mi + ml, end);
            if ml > best {
                if ml > end_idx - mi {
                    end_idx = mi + ml;
                }
                best = ml;
                self.ms.push(Match {
                    off: cur - mi,
                    len: ml,
                });
                if ml > OPT_NUM || cur + ml == end {
                    break;
                }
            }
            if src[mi + ml] < src[cur + ml] {
                bt[sp] = m as u32;
                cs = ml;
                sp = 2 * (mi & mask) + 1;
                m = bt[sp] as usize;
            } else {
                bt[lp] = m as u32;
                cl = ml;
                lp = 2 * (mi & mask);
                m = bt[lp] as usize;
            }
            n -= 1;
        }
        (bt[sp], bt[lp]) = (0, 0);
        self.next = end_idx - 8;
        self.ms.len()
    }

    /// Prices the literal lengths of a run of ll literals.
    fn ll_price(&self, mut ll: usize) -> isize {
        if !self.simd {
            return hdr(ll) as isize * BYTE;
        }
        if ll == 0 {
            return 0;
        }
        if self.max_op != 0 && ll > MAX_LEN {
            return self.ll_parts_price(ll);
        }
        let st = &self.st;
        let mut p = 0;
        if ll > MAX_LONG {
            // emit_copy_lits adds operations of MAX_LONG literals.
            let ops = (ll - 1) / MAX_LONG;
            p = ops as isize
                * (st.tok_b - st.tok_w[3] + st.ll_b - st.ll_w[MAX_LEN + 1] + st.esc_b
                    - st.esc_w[255]) as isize;
            ll -= ops * MAX_LONG;
        }
        if ll > MAX_LEN {
            return p
                + (st.ll_b - st.ll_w[MAX_LEN + 1] + st.esc_b - st.esc_w[ll - MAX_LEN - 1])
                    as isize;
        }
        p + (st.ll_b - st.ll_w[ll]) as isize
    }

    /// ll_price with max_length: as the emitters split literal runs, operations of max_op
    /// literals while the rest doesn't fit one operation.
    fn ll_parts_price(&self, mut ll: usize) -> isize {
        let st = &self.st;
        let max_op = st.max_op_or();
        let ops = (ll - 1) / max_op;
        let p = ops as isize
            * (st.tok_b - st.tok_w[3] + st.ll_b - st.ll_w[MAX_LEN + 1] + st.esc_b
                - st.esc_w[max_op - MAX_LEN - 1]) as isize;
        ll -= ops * max_op;
        if ll > MAX_LEN {
            return p
                + (st.ll_b - st.ll_w[MAX_LEN + 1] + st.esc_b - st.esc_w[ll - MAX_LEN - 1])
                    as isize;
        }
        p + (st.ll_b - st.ll_w[ll]) as isize
    }

    /// Prices a match of ml bytes at an offset from 32, from p0 and the token bits t, as
    /// emit_long takes it with max_length: in operations of up to max_op, those after the first
    /// at the repeat offset.
    fn parts_price(&self, p0: isize, mut t: usize, mut ml: usize) -> isize {
        let st = &self.st;
        let mut price = p0;
        while ml > 0 {
            let n = ml.min(st.max_op_or());
            price += if n > MAX_LEN {
                (st.tok_b - st.tok_w[(MAX_LEN + 1) << 2 | t] + st.esc_b - st.esc_w[n - MAX_LEN - 1])
                    as isize
            } else {
                (st.tok_b - st.tok_w[n << 2 | t]) as isize
            };
            ml -= n;
            if ml > 0 {
                t = 1;
                price += self.op_cost;
            }
        }
        price
    }

    fn lit_price(&self, src: &[u8], pos: usize) -> isize {
        if !self.simd {
            return BYTE;
        }
        self.st.lit_price(src[pos])
    }

    fn off_price(&self, off: usize) -> isize {
        let (s, raw) = off_sym(off);
        (self.st.off_b - self.st.off_w[s]) as isize + raw as isize * 256
    }

    /// Returns the entries of the phrase book that match at cur in ent_all: of each length the
    /// one of the lowest number, which costs least, longest first. Go's `entAll`. cur + 8 <=
    /// src.len() must hold.
    fn ent_all(&mut self, ph: Option<PhraseChains<'_>>, src: &[u8], cur: usize) -> usize {
        self.es.clear();
        let Some(ph) = ph else {
            return 0;
        };
        // SAFETY: by the caller.
        let cv = unsafe { load64(src, cur) };
        let mut last = 0;
        for e in ph.chain(cv) {
            if e.n != last && ph.is_at(e, src, cur, cv) {
                self.es.push(Ent {
                    idx: e.idx as u32,
                    len: e.n as u32,
                });
                last = e.n;
            }
        }
        self.es.len()
    }

    /// Prices the entries of ent_all from `opt[cur]` as relax_simd and relax_classic price
    /// matches, each at its whole length, and returns the new last position. Entries leave the
    /// repeat offset as it is. Go's `relaxEnts`.
    fn relax_ents(&mut self, cur: usize, mut last_pos: usize) -> usize {
        let st = self.opt[cur];
        let ll = st.litlen as usize;
        // A SIMD entry is a token with the literal bit, and the raw bits of its number
        // (SPEC_DICT.md 2.4).
        let t = ll.min(1) << 1;
        for i in 0..self.es.len() {
            let e = self.es[i];
            let pos = cur + e.len as usize;
            if pos >= OPT_NUM {
                continue;
            }
            let price = if self.simd {
                let b = bit_len(e.idx as usize + 1) as usize - 1;
                st.price as isize
                    + 51
                    + self.op_cost
                    + (self.st.tok_b - self.st.tok_w[(ENT_CODE + b) << 2 | t]) as isize
                    + (b << 8) as isize
            } else {
                // The price of opt[cur] has the header of the literals, which fused literals
                // don't take.
                st.price as isize
                    + (entry_cost(ll, e.idx as usize) as isize - hdr(ll) as isize) * BYTE
            };
            if pos > last_pos || price < self.opt[pos].price as isize {
                while last_pos < pos {
                    last_pos += 1;
                    self.opt[last_pos] = Opt {
                        price: MAX_PRICE,
                        litlen: 1,
                        ..Opt::default()
                    };
                }
                self.opt[pos] = Opt {
                    price: price as i32,
                    off: ENTRY | e.idx,
                    mlen: e.len,
                    litlen: 0,
                    rep: st.rep,
                };
            }
        }
        last_pos
    }

    /// Prices the matches ms, at most SUFFICIENT long, from opt[cur], where r0 is the repeat
    /// offset that was searched, and keeps the cheaper path at the positions they reach. It
    /// returns the new last position.
    pub(super) fn relax_simd(&mut self, cur: usize, mut last_pos: usize, r0: usize) -> usize {
        let st = self.opt[cur];
        let (rep, litlen) = (st.rep as usize, st.litlen as usize);
        let (tok_b, esc_b) = (self.st.tok_b as isize, self.st.esc_b as isize);
        let (min_rep, op_cost) = (self.min_rep, self.op_cost);
        let min_new = if self.short { 3 } else { 4 };
        // The offset and the token bits are the same for every length. zstd adds 51 to an
        // operation, for fewer of them, and short parses op_cost. The constants of a match have
        // the bases of the streams that its lengths take a value of.
        let base = st.price as isize + 51 + op_cost + tok_b;
        let t0 = if litlen > 0 { 2 } else { 0 };
        let mut prev = 0;
        for i in 0..self.ms.len() {
            let Match { off, len } = self.ms[i];
            let (mut start, mut t, mut p0) = (min_new, t0, base);
            if off == r0 {
                start = min_rep;
            }
            if off == rep {
                t |= 1;
                start = start.max(self.min_rep_opt);
                if litlen == 0 {
                    // As rep_for: a match at the repeat offset without literals takes at least 4
                    // bytes.
                    start = start.max(4);
                }
            } else {
                p0 += self.off_price(off);
                let mm = if !self.min_near {
                    self.min_match
                } else if off > NEAR_OFF {
                    6
                } else {
                    5
                };
                start = start.max(mm);
            }
            start = start.max(prev + 1);
            prev = len;
            // A match over 32 bytes needs an offset of at least 32: 32 bytes, then a repeat, or
            // the rest at a multiple of the offset.
            let (tok_w, esc_w) = (&self.st.tok_w, &self.st.esc_w);
            let p_esc = p0 - tok_w[(MAX_LEN + 1) << 2 | t] as isize + esc_b;
            let (mut p32, mut p64, mut rep_long) = (0, 0, off);
            if off < MAX_LEN {
                rep_long = rep_after(off, 3 * MAX_LEN);
                p32 = p0 - tok_w[MAX_LEN << 2 | t] as isize + op_cost + tok_b;
                p64 = p32 + self.off_price(rep_long) - tok_w[(MAX_LEN + 1) << 2] as isize + esc_b;
            }
            for ml in (start..=len).rev() {
                let (price, r) = if ml <= MAX_LEN {
                    (p0 - tok_w[ml << 2 | t] as isize, off)
                } else if off >= MAX_LEN && self.max_op != 0 && ml > self.max_op {
                    // parts_price adds the base of each token.
                    (self.parts_price(p0 - tok_b, t, ml), off)
                } else if off >= MAX_LEN {
                    (p_esc - esc_w[ml - MAX_LEN - 1] as isize, off)
                } else if ml <= 2 * MAX_LEN {
                    (p32 - tok_w[(ml - MAX_LEN) << 2 | 1] as isize, off)
                } else if self.max_op != 0 && ml - MAX_LEN > self.max_op {
                    let p = p32 - tok_b + self.off_price(rep_long);
                    (self.parts_price(p, 0, ml - MAX_LEN), rep_long)
                } else {
                    (p64 - esc_w[ml - 2 * MAX_LEN - 1] as isize, rep_long)
                };
                let pos = cur + ml;
                if pos > last_pos || price < self.opt[pos].price as isize {
                    while last_pos < pos {
                        last_pos += 1;
                        self.opt[last_pos] = Opt {
                            price: MAX_PRICE,
                            litlen: 1,
                            ..Opt::default()
                        };
                    }
                    self.opt[pos] = Opt {
                        price: price as i32,
                        off: off as u32,
                        mlen: ml as u32,
                        litlen: 0,
                        rep: r as u32,
                    };
                }
            }
        }
        last_pos
    }

    /// relax_simd for classic blocks, of type 5 with T5. It goes through the lengths upwards,
    /// which reaches the same paths: each position gets one length, and all prices are below
    /// MAX_PRICE.
    fn relax_classic<const T5: bool>(
        &mut self,
        cur: usize,
        mut last_pos: usize,
        r0: usize,
    ) -> usize {
        let st = self.opt[cur];
        let (rep, litlen) = (st.rep as usize, st.litlen as usize);
        let (mut prev, mut step) = (0, 0);
        for i in 0..self.ms.len() {
            let Match { off, len } = self.ms[i];
            let mut ml = if off == r0 { self.min_rep } else { 4 };
            ml = ml.max(prev + 1);
            prev = len;
            while ml <= len {
                while ml > CLASSIC_STEPS[step + 1] {
                    step += 1;
                }
                let price =
                    st.price as isize + classic_size(off, ml, litlen, rep, T5) as isize * BYTE;
                let end = len.min(CLASSIC_STEPS[step + 1]);
                for ml in ml..=end {
                    let pos = cur + ml;
                    if pos > last_pos || price < self.opt[pos].price as isize {
                        while last_pos < pos {
                            last_pos += 1;
                            self.opt[last_pos] = Opt {
                                price: MAX_PRICE,
                                litlen: 1,
                                ..Opt::default()
                            };
                        }
                        self.opt[pos] = Opt {
                            price: price as i32,
                            off: off as u32,
                            mlen: ml as u32,
                            litlen: 0,
                            rep: off as u32,
                        };
                    }
                }
                ml = end + 1;
            }
        }
        last_pos
    }

    fn rep_after(&self, off: usize, ml: usize) -> usize {
        if self.simd { rep_after(off, ml) } else { off }
    }

    /// Sets seqs to the sequences of `src[s0..]`, after the content `src[..s0]`, starting with
    /// repeat offset r0. Literals follow the last one. snap, if set, is the tree of the content,
    /// which parse copies instead of inserting the content, and whether parse borrows its heads
    /// from the pool of snap instead of copying them (see [`Snap::lend`]). ph, if set, is the index
    /// of a phrase book, whose entries a classic block of type 5 or a SIMD block of type 4 copies.
    pub(super) fn parse(
        &mut self,
        src: &[u8],
        s0: usize,
        r0: usize,
        snap: (Option<&Snap>, bool),
        ph: Option<PhraseChains<'_>>,
    ) {
        let n = src.len();
        self.seqs.clear();
        self.hash_bits = hash_bits(n);
        let size = 1 << self.hash_bits;
        let heads = match snap {
            (Some(s), true) => Some(s.lend(&mut self.hash)),
            (Some(s), false) => {
                self.hash.resize(size, 0);
                self.hash.copy_from_slice(&s.hash);
                None
            }
            (None, _) => {
                self.hash.clear();
                self.hash.resize(size, 0);
                None
            }
        };
        // Every position writes its children when it is inserted, before the tree can lead to
        // it, so bt needs no clear.
        self.bt_mask = (1 << bit_len(self.max_off)) - 1;
        let size = 2 * (self.bt_mask + 1);
        if self.bt.len() < size {
            self.bt = vec![0; size];
        }
        self.next = 0;
        if let Some(s) = snap.0 {
            // The positions of the content are below max_off, so their nodes are where the
            // snapshot has them.
            self.bt[..s.bt.len()].copy_from_slice(&s.bt);
            self.next = s.next;
        }
        // The content of a dictionary goes into the tree first, compared up to its end only, so
        // that the tree of the content doesn't depend on the block, and a snapshot can hold it.
        while self.next < s0 {
            self.next += self.insert(src, self.next, s0);
        }
        if self.short {
            // Sized like the tree heads, as clearing dominates small blocks.
            self.hash3_bits = bit_len(n.wrapping_sub(1)).clamp(10, HASH3_BITS);
            self.hash3.clear();
            self.hash3.resize(1 << self.hash3_bits, 0);
        }
        self.next3 = 0;
        match ph {
            Some(_) => self.parse_ops::<true>(src, s0, r0, ph),
            None => self.parse_ops::<false>(src, s0, r0, None),
        }
        if let (Some(s), Some(own)) = (snap.0, heads) {
            // Positions from ilimit on are not inserted.
            s.give(self, own, src, n.saturating_sub(8));
        }
    }

    /// The dynamic program of [`Parser::parse`], with the phrase book ph if PH. Without one, it
    /// compiles as before blocks took entries.
    #[inline(never)]
    fn parse_ops<const PH: bool>(
        &mut self,
        src: &[u8],
        s0: usize,
        r0: usize,
        ph: Option<PhraseChains<'_>>,
    ) {
        let n = src.len();
        if self.simd {
            self.st.set_prices();
        }
        let ilimit = n.saturating_sub(8);
        let (mut ip, mut anchor, mut rep) = (s0.max(1), s0, r0);
        if PH && s0 == 0 && !self.simd {
            // No match can start at 0, but an entry can. get_all then inserts 0 as the step to 1
            // would.
            ip = 0;
        }
        while ip < ilimit {
            let litlen = ip - anchor;
            let r0 = self.rep_for(rep, litlen);
            let nm = self.get_all(src, ip, n, r0);
            let ne = if PH { self.ent_all(ph, src, ip) } else { 0 };
            if nm + ne == 0 {
                ip += 1;
                continue;
            }
            self.opt[0] = Opt {
                price: self.ll_price(litlen) as i32,
                litlen: litlen as u32,
                rep: rep as u32,
                ..Opt::default()
            };
            // Without matches, the entries.
            let l = match self.ms.last() {
                Some(&l) => l,
                None => Match { off: 0, len: 0 },
            };
            let (mut last, mut last_pos, mut cur) = (long_opt(l), l.len, 0);
            if l.len <= SUFFICIENT {
                if PH && let Some(e) = self.es.first() {
                    last_pos = last_pos.max(e.len as usize);
                }
                for pos in 1..=last_pos {
                    self.opt[pos] = Opt {
                        price: MAX_PRICE,
                        litlen: (litlen + pos) as u32,
                        ..Opt::default()
                    };
                }
                if self.simd {
                    self.relax_simd(0, last_pos, r0);
                } else {
                    self.relax_classic::<PH>(0, last_pos, r0);
                }
                if PH {
                    self.relax_ents(0, last_pos);
                }
                self.opt[last_pos + 1].price = MAX_PRICE;
                let mut immediate = false;
                cur = 1;
                while cur <= last_pos {
                    let inr = ip + cur;
                    let prev = self.opt[cur - 1];
                    let ll = prev.litlen as usize + 1;
                    let price =
                        prev.price as isize + self.lit_price(src, inr - 1) + self.ll_price(ll)
                            - self.ll_price(ll - 1);
                    if price <= self.opt[cur].price as isize {
                        let mut old = self.opt[cur];
                        self.opt[cur] = Opt {
                            price: price as i32,
                            litlen: ll as u32,
                            ..prev
                        };
                        // zstd's rescue of a match that the literal replaced: the match, then a
                        // literal. Classic blocks don't need it, as a literal after a match
                        // always costs its header.
                        if self.simd && old.litlen == 0 && old.mlen > 0 && inr < n {
                            let w1 =
                                old.price as isize + self.lit_price(src, inr) + self.ll_price(1);
                            let wm = price + self.lit_price(src, inr) + self.ll_price(ll + 1)
                                - self.ll_price(ll);
                            if w1 < wm && w1 < self.opt[cur + 1].price as isize {
                                (old.litlen, old.price) = (1, w1 as i32);
                                self.opt[cur + 1] = old;
                                if cur + 1 > last_pos {
                                    last_pos = cur + 1;
                                    self.opt[last_pos + 1].price = MAX_PRICE;
                                }
                            }
                        }
                    }
                    if inr >= ilimit {
                        cur += 1;
                        continue;
                    }
                    if cur == last_pos {
                        break;
                    }
                    let st = self.opt[cur];
                    let r0 = self.rep_for(st.rep as usize, st.litlen as usize);
                    let nm = self.get_all(src, inr, n, r0);
                    let ne = if PH { self.ent_all(ph, src, inr) } else { 0 };
                    if nm + ne == 0 {
                        cur += 1;
                        continue;
                    }
                    if let Some(&l) = self.ms.last()
                        && (l.len > SUFFICIENT || cur + l.len >= OPT_NUM || inr + l.len >= n)
                        // As relax_simd: a SIMD repeat without literals takes at least 4 bytes.
                        // After an entry, which keeps the repeat offset, the 3-byte hash can find
                        // a shorter one at the end of the window.
                        && (l.len >= 4 || !self.simd || st.litlen > 0 || l.off != st.rep as usize)
                    {
                        (last, last_pos, immediate) = (long_opt(l), cur + l.len, true);
                        break;
                    }
                    last_pos = if self.simd {
                        self.relax_simd(cur, last_pos, r0)
                    } else {
                        self.relax_classic::<PH>(cur, last_pos, r0)
                    };
                    if PH {
                        last_pos = self.relax_ents(cur, last_pos);
                    }
                    self.opt[last_pos + 1].price = MAX_PRICE;
                    cur += 1;
                }
                if !immediate {
                    last = self.opt[last_pos];
                    if last.mlen == 0 {
                        ip += last_pos;
                        continue;
                    }
                    cur = last_pos - (last.mlen + last.litlen) as usize;
                }
            }
            // Backtrace from the match of last, which starts at cur.
            self.tmp.clear();
            let (mut s, mut sp) = (last, cur);
            loop {
                let nx = self.opt[sp];
                self.tmp.push(Seq {
                    ll: nx.litlen,
                    off: s.off,
                    ml: s.mlen,
                });
                if nx.mlen == 0 {
                    break;
                }
                s = nx;
                sp -= (nx.litlen + nx.mlen) as usize;
            }
            let prev = anchor;
            for &q in self.tmp.iter().rev() {
                if self.simd {
                    self.st
                        .update::<PH>(&src[anchor..anchor + q.ll as usize], q, rep);
                }
                self.seqs.push(q);
                // Entries keep the repeat offset.
                if !PH || q.off & ENTRY == 0 {
                    rep = self.rep_after(q.off as usize, q.ml as usize);
                }
                anchor += (q.ll + q.ml) as usize;
            }
            if self.simd {
                // Rescale when the committed input passes a multiple of RESCALE. Positions
                // without matches move ip ahead without committing their literals, so compare
                // with the last anchor. Go's (0-1)/RESCALE is 0 too.
                if prev.saturating_sub(1) / RESCALE != (anchor - 1) / RESCALE {
                    self.st.rescale();
                }
                self.st.set_prices();
            }
            ip = anchor;
        }
    }

    /// Returns the repeat offset to search after litlen literals. A SIMD operation without
    /// literals gets no repeat candidate: it would only split the match before it, and it bounds
    /// the operations of a block.
    pub(super) fn rep_for(&self, rep: usize, litlen: usize) -> usize {
        if self.simd && litlen == 0 { 0 } else { rep }
    }
}

/// The path of a match longer than the dynamic program prices, which is committed at once.
fn long_opt(m: Match) -> Opt {
    Opt {
        off: m.off as u32,
        mlen: m.len as u32,
        ..Opt::default()
    }
}

/// zstd's WEIGHT with fractional bits: about 256*log2(x+1).
fn weight(x: u32) -> i32 {
    let s = x.wrapping_add(1);
    let h = s.ilog2();
    (h * 256) as i32 + ((s << 8) >> h) as i32
}

fn sum(t: &[u32]) -> u32 {
    t.iter().fold(0, |n, &v| n.wrapping_add(v))
}

impl Stats {
    pub(super) fn new() -> Stats {
        Stats {
            lit: [0; 256],
            tok: [0; ENT_TOKS],
            ll: [0; 34],
            off: [0; 176],
            esc: [0; 256],
            lit_sum: 0,
            tok_sum: 0,
            ll_sum: 0,
            off_sum: 0,
            esc_sum: 0,
            stored: 0,
            lit_w: [0; 256],
            tok_w: [0; ENT_TOKS],
            ll_w: [0; 34],
            off_w: [0; 176],
            esc_w: [0; 256],
            lit_b: 0,
            tok_b: 0,
            ll_b: 0,
            off_b: 0,
            esc_b: 0,
            max_op: 0,
        }
    }

    /// Starts the statistics of the block src, as the first block of ZSTD_rescaleFreqs.
    pub(super) fn init(&mut self, src: &[u8]) {
        let mut h = [0u32; 256];
        for &b in src {
            h[b as usize] += 1;
        }
        for (l, &c) in self.lit.iter_mut().zip(&h) {
            *l = (c >> 8) + c.min(1);
        }
        for (i, v) in self.tok.iter_mut().enumerate() {
            *v = u32::from(i < 136);
        }
        for (i, v) in self.ll.iter_mut().enumerate() {
            *v = i.min(1) as u32;
        }
        for (i, v) in self.off.iter_mut().enumerate() {
            *v = i.min(1) as u32;
        }
        self.esc.fill(1);
        (self.lit_sum, self.tok_sum, self.ll_sum) = (sum(&self.lit), sum(&self.tok), sum(&self.ll));
        (self.off_sum, self.esc_sum) = (sum(&self.off), sum(&self.esc));
        self.stored = if src.len() <= STORED_MAX {
            ALL_STORED
        } else {
            0
        };
        self.weigh();
    }

    /// Sets the weights of all counts, after init and rescale.
    fn weigh(&mut self) {
        for (w, &v) in self.lit_w.iter_mut().zip(&self.lit) {
            *w = weight(v);
        }
        let stored = self.stored;
        let set = |k: usize, f: &[u32], w: &mut [i32]| {
            for (w, &v) in w.iter_mut().zip(f) {
                *w = stream_weight(stored, k, v);
            }
        };
        set(TOK, &self.tok, &mut self.tok_w);
        set(LL, &self.ll, &mut self.ll_w);
        set(OFFC, &self.off, &mut self.off_w);
        set(ESC, &self.esc, &mut self.esc_w);
    }

    /// ZSTD_setBasePrices: sets the bases.
    fn set_prices(&mut self) {
        let stored = self.stored;
        let base = |k: usize, sum: u32| {
            if stored >> k & 1 != 0 {
                BYTE as i32
            } else {
                weight(sum)
            }
        };
        self.lit_b = weight(self.lit_sum);
        (self.tok_b, self.ll_b) = (base(TOK, self.tok_sum), base(LL, self.ll_sum));
        (self.off_b, self.esc_b) = (base(OFFC, self.off_sum), base(ESC, self.esc_sum));
    }

    /// Returns the price of literal b, which is at least 1 bit.
    fn lit_price(&self, b: u8) -> isize {
        (self.lit_b - self.lit_w[b as usize].min(self.lit_b - 256)) as isize
    }

    /// ZSTD_scaleStats. Every value gets a count of at least 1, as there, but for the tokens of
    /// fill 0: only entry tokens have a count of 0, which they keep.
    pub(super) fn rescale(&mut self) {
        fn sc(t: &mut [u32], log_target: u32, fill: u32) -> u32 {
            let f = sum(t) >> log_target;
            if f > 1 {
                let sh = f.ilog2();
                for v in t.iter_mut() {
                    *v = (*v >> sh) + (*v | fill).min(1);
                }
            }
            sum(t)
        }
        self.lit_sum = sc(&mut self.lit, 12, 1);
        self.tok_sum = sc(&mut self.tok, 11, 0);
        self.ll_sum = sc(&mut self.ll, 11, 1);
        self.off_sum = sc(&mut self.off, 11, 1);
        self.esc_sum = sc(&mut self.esc, 11, 1);
        self.weigh();
    }

    /// Adds a committed sequence, after the literals lits, to the statistics, as the SIMD
    /// emitters write it. Only with a phrase book (PH) can it be an entry.
    fn update<const PH: bool>(&mut self, lits: &[u8], q: Seq, rep: usize) {
        let (off, mut ml) = (q.off as usize, q.ml as usize);
        for &b in lits {
            self.lit[b as usize] += 2;
            self.lit_w[b as usize] = weight(self.lit[b as usize]);
        }
        self.lit_sum += 2 * lits.len() as u32;
        let mut t = 0;
        let mut ll = q.ll as usize;
        if ll > 0 {
            t = 2;
            // As the emitters split literal runs.
            let max_op = self.max_op_or();
            while ll > max_op {
                self.add_tok(3);
                self.add_ll(MAX_LEN + 1);
                self.add_esc(max_op - MAX_LEN - 1);
                ll -= max_op;
            }
            if ll > MAX_LEN {
                self.add_ll(MAX_LEN + 1);
                self.add_esc(ll - MAX_LEN - 1);
            } else {
                self.add_ll(ll);
            }
        }
        if PH && q.off & ENTRY != 0 {
            // Entry off & !ENTRY, whose number has bit_len(number + 1) - 1 raw bits.
            let b = bit_len((q.off & !ENTRY) as usize + 1) as usize - 1;
            self.add_tok((ENT_CODE + b) << 2 | t);
            return;
        }
        if off == rep {
            t |= 1;
        } else {
            self.add_off(off);
        }
        if off < MAX_LEN && ml > MAX_LEN {
            self.add_tok(MAX_LEN << 2 | t);
            ml -= MAX_LEN;
            if ml > MAX_LEN {
                self.add_off(rep_after(off, ml + MAX_LEN));
                t = 0;
            } else {
                t = 1;
            }
        }
        loop {
            // As emit_long.
            let n = ml.min(self.max_op_or());
            if n > MAX_LEN {
                self.add_tok((MAX_LEN + 1) << 2 | t);
                self.add_esc(n - MAX_LEN - 1);
            } else {
                self.add_tok(n << 2 | t);
            }
            ml -= n;
            if ml == 0 {
                return;
            }
            t = 1;
        }
    }

    /// Returns the longest operation: max_op, or MAX_LONG without max_length (0, also in parsers
    /// that tests set up without parse_simd).
    fn max_op_or(&self) -> usize {
        if self.max_op == 0 {
            MAX_LONG
        } else {
            self.max_op
        }
    }

    fn add_tok(&mut self, v: usize) {
        self.tok[v] += 1;
        self.tok_sum += 1;
        self.tok_w[v] = stream_weight(self.stored, TOK, self.tok[v]);
    }

    fn add_ll(&mut self, v: usize) {
        self.ll[v] += 1;
        self.ll_sum += 1;
        self.ll_w[v] = stream_weight(self.stored, LL, self.ll[v]);
    }

    fn add_esc(&mut self, v: usize) {
        self.esc[v] += 1;
        self.esc_sum += 1;
        self.esc_w[v] = stream_weight(self.stored, ESC, self.esc[v]);
    }

    fn add_off(&mut self, off: usize) {
        let s = off_sym(off).0;
        self.off[s] += 1;
        self.off_sum += 1;
        self.off_w[s] = stream_weight(self.stored, OFFC, self.off[s]);
    }
}

/// Returns the weight of a count of v in operation stream k, with the stored bits of
/// [`Stats::stored`].
fn stream_weight(stored: u8, k: usize, v: u32) -> i32 {
    if stored >> k & 1 != 0 { 0 } else { weight(v) }
}

/// Returns the offset symbol of off and its count of raw bits.
fn off_sym(off: usize) -> (usize, usize) {
    let b = bit_len(off | 8) as usize - 4;
    (8 * b + (off >> b), b)
}

/// Returns the repeat offset after a SIMD match: a long match with a short period continues at a
/// multiple.
pub(super) fn rep_after(off: usize, ml: usize) -> usize {
    if off < MAX_LEN && ml > 2 * MAX_LEN {
        return off * MAX_LEN.div_ceil(off);
    }
    off
}

/// Returns the size of the header of n literals, or of a repeat of n bytes, in a classic block.
fn hdr(n: usize) -> usize {
    match n {
        0 => 0,
        1..=29 => 1,
        30..=285 => 2,
        286..=65565 => 3,
        _ => 4,
    }
}

fn copy2_size(ml: usize) -> usize {
    match ml {
        ..=64 => 3,
        65..=319 => 4,
        320..=65599 => 5,
        _ => 6,
    }
}

/// Returns the size of the cheapest copy in a classic block, less the literal header that a fused
/// copy absorbs.
fn classic_copy(off: usize, ml: usize, litlen: usize) -> usize {
    let mut best = 1 << 20;
    if off <= MAX_COPY1_OFFSET {
        best = match ml {
            ..=18 => 2,
            19..=273 => 3,
            _ => 2 + hdr(ml - 18),
        };
    }
    if (MIN_COPY2_OFFSET..=MAX_COPY2_OFFSET).contains(&off) {
        let mut s = copy2_size(ml);
        if (1..=MAX_COPY2_LITS).contains(&litlen) && ml <= COPY2_LIT_MAX_LEN {
            s -= 1;
        }
        best = best.min(s);
    }
    if off >= MIN_COPY3_OFFSET {
        let mut s = copy2_size(ml) + 1;
        if (1..=MAX_COPY3_LITS).contains(&litlen) {
            s -= 1;
        }
        best = best.min(s);
    }
    best
}

/// Returns the size of a match of ml bytes at off after litlen literals in a classic block, as
/// classic_copy, or of a repeat if off is rep. With t5, the block is of type 5.
fn classic_size(off: usize, ml: usize, litlen: usize, rep: usize, t5: bool) -> usize {
    if off != rep {
        return classic_copy(off, ml, litlen);
    }
    // Type 5 has no repeats of 26-29 bytes: they take two.
    hdr(ml) + usize::from(t5 && ml.wrapping_sub(26) < 4)
}

/// The lengths after which classic_size can change: from one to the next, relax_classic prices a
/// match once.
const CLASSIC_STEPS: [usize; 14] = [
    0,
    COPY2_LIT_MAX_LEN,
    18,
    25,
    29,
    64,
    273,
    285,
    303,
    319,
    65565,
    65583,
    65599,
    usize::MAX,
];

/// Writes seqs and the literals after them to dst, and returns the size, or 0 if src doesn't
/// compress. seqs start at s0 with repeat offset r0. With T5, the block is of type 5, and it
/// reports whether it has entries, which S gets with the copies. Go's `ultraEmitClassic`.
fn emit_classic<S: Sink, const T5: bool>(
    dst: &mut [u8],
    src: &[u8],
    seqs: &[Seq],
    s0: usize,
    r0: usize,
) -> (usize, bool) {
    let (mut d, mut anchor, mut rep, mut ents) = (0, s0, r0, false);
    let limit = (src.len() - s0) as isize - 5;
    for q in seqs {
        let lits = &src[anchor..anchor + q.ll as usize];
        let (off, ml, nl) = (q.off as usize, q.ml as usize, lits.len());
        // The emitters store up to 12 bytes past the literals. When that could pass the end of
        // dst, emit to a scratch buffer and keep it only if it fits.
        if dst.len() - d < nl + 16 {
            let mut tmp = vec![0; nl + 16];
            let n = emit_op::<T5>(&mut tmp, lits, off, ml, rep);
            if (d + n) as isize > limit {
                return (0, false);
            }
            dst[d..d + n].copy_from_slice(&tmp[..n]);
            d += n;
        } else {
            d += emit_op::<T5>(&mut dst[d..], lits, off, ml, rep);
        }
        if !T5 || q.off & ENTRY == 0 {
            if S::ON {
                S::copy(anchor + nl - s0, ml, off, off == rep);
            }
            rep = off;
        } else {
            ents = true;
            if S::ON {
                S::entry(off & !(ENTRY as usize));
            }
        }
        anchor += nl + ml;
        if d as isize > limit {
            return (0, false);
        }
    }
    let nl = src.len() - anchor;
    if (d + nl + emit_literal_size_n(nl)) as isize > limit {
        return (0, false);
    }
    (d + emit_literal(&mut dst[d..], &src[anchor..]), ents)
}

/// Writes lits, then a match of ml bytes at off in the encoding that the parser priced, or an
/// entry for an offset with [`ENTRY`], and returns the size. With T5, the block is of type 5. dst
/// must have room for 16 bytes more than the literals.
fn emit_op<const T5: bool>(
    dst: &mut [u8],
    lits: &[u8],
    off: usize,
    ml: usize,
    rep: usize,
) -> usize {
    let nl = lits.len();
    if T5 && off & ENTRY as usize != 0 {
        return emit_entry(dst, lits, off & !(ENTRY as usize));
    }
    if off == rep {
        let d = emit_literal(dst, lits);
        if T5 {
            return d + emit_repeat_t5(&mut dst[d..], ml);
        }
        return d + emit_repeat(&mut dst[d..], ml);
    }
    if (1..=MAX_COPY2_LITS).contains(&nl)
        && (MIN_COPY2_OFFSET..=MAX_COPY2_OFFSET).contains(&off)
        && ml <= COPY2_LIT_MAX_LEN
    {
        return emit_copy_lits2(dst, lits, off, ml);
    }
    if (1..=MAX_COPY3_LITS).contains(&nl) && off >= MIN_COPY3_OFFSET {
        return emit_copy_lits3(dst, lits, off, ml);
    }
    let d = emit_literal(dst, lits);
    // emit_copy takes Copy1 up to its offset limit, where Copy2 can be smaller.
    if (MIN_COPY2_OFFSET..=MAX_COPY2_OFFSET).contains(&off)
        && copy2_size(ml) <= classic_copy(off, ml, 0)
    {
        return d + encode_copy2(&mut dst[d..], off, ml);
    }
    d + emit_copy(&mut dst[d..], off, ml)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thread keeps its parser after blocks of up to KEEP_MAX bytes only.
    #[test]
    #[cfg_attr(miri, ignore = "MiB tables")]
    fn keeps_small_parsers() {
        let (src, mut dst) = (vec![0; KEEP_MAX + 1], vec![0; KEEP_MAX + 32]);
        for (n, keep) in [(KEEP_MAX, true), (KEEP_MAX + 1, false), (100, true)] {
            encode_block(&mut dst, &src[..n]);
            assert_eq!(PARSERS.take().is_some(), keep, "{n} bytes");
        }
    }

    /// An UltraSimd parse with options leaves none of them in the thread's parser for a classic
    /// one: the copy of 80000 random bytes is past the back-reference limit of 64 KiB.
    #[test]
    #[cfg_attr(miri, ignore = "MiB tables")]
    fn classic_after_simd_options() {
        let mut x = 1u64;
        let r: Vec<u8> = (0..80_000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let src = [&r[..], &r[..]].concat();
        let opts = crate::EncodeOptions::new()
            .limit_back_ref(3)
            .min_match(5)
            .max_length(3);
        let (mut want, mut simd, mut got) = (Vec::new(), Vec::new(), Vec::new());
        crate::encode(&mut want, &src, Level::Ultra).unwrap();
        crate::encode_opt(&mut simd, &src, Level::UltraSimd, &opts).unwrap();
        crate::encode(&mut got, &src, Level::Ultra).unwrap();
        assert!(got == want, "{} bytes, {} before", got.len(), want.len());
    }

    /// TestUltraClassicSteps: the size of a classic match only changes after the lengths of
    /// CLASSIC_STEPS.
    #[test]
    #[cfg_attr(miri, ignore = "no unsafe code, 37M sizes")]
    fn classic_steps() {
        let step = &CLASSIC_STEPS[..CLASSIC_STEPS.len() - 1];
        for off in [
            1,
            63,
            64,
            1024,
            1025,
            65535,
            65536,
            65599,
            65600,
            MAX_COPY3_OFFSET,
        ] {
            for nl in 0..MAX_COPY2_LITS + 3 {
                for rep in [off, off + 1] {
                    for t5 in [false, true] {
                        for ml in 2..=1 << 17 {
                            let a = classic_size(off, ml - 1, nl, rep, t5);
                            let b = classic_size(off, ml, nl, rep, t5);
                            assert!(
                                a == b || step.contains(&(ml - 1)),
                                "offset {off}, {nl} literals, repeat {rep}, t5 {t5}: {} bytes take {a}, {ml} take {b}",
                                ml - 1
                            );
                        }
                    }
                }
            }
        }
    }

    /// TestUltraClassicPrices: every operation Level::Ultra emits takes the bytes its parser
    /// priced.
    #[test]
    fn classic_prices() {
        let (lits, mut dst) = ([0u8; MAX_COPY2_LITS + 1], [0u8; 32]);
        let lens: Vec<usize> = if cfg!(miri) {
            vec![1, 3, 4, 11, 12, 18, 19, 64, 65, 273, 274, 319, 320]
        } else {
            (1..=400).collect()
        };
        let lens = lens
            .into_iter()
            .chain([65565, 65566, 65599, 65600, 65601, 1 << 20]);
        for ml in lens {
            for off in [
                1,
                63,
                64,
                1024,
                1025,
                65535,
                65536,
                65599,
                65600,
                MAX_COPY3_OFFSET,
            ] {
                for nl in 0..=lits.len() {
                    for rep in [off, off + 1] {
                        let mut want = hdr(nl) + nl + hdr(ml);
                        if rep != off {
                            if ml < 4 {
                                continue;
                            }
                            want = hdr(nl) + nl + classic_copy(off, ml, nl);
                        }
                        let got = emit_op::<false>(&mut dst, &lits[..nl], off, ml, rep);
                        assert_eq!(
                            got, want,
                            "{nl} literals, {ml} bytes at offset {off}, repeat {rep}"
                        );
                    }
                }
            }
        }
    }
}
