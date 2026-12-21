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

//! The SIMD blocks of LevelUltraSIMD, the part of Go's `encode_ultra.go` on its `simdEncoder`.
//! The parser is in `block/encode_ultra.rs`.

use crate::block::Sink;
use std::cell::Cell;

use super::encode::{
    BLOCK_BITS, Coder, Encoder, LEVEL_SMALLEST, LEVEL_ULTRA, Scratch, Table, log2,
};
use super::opts::{BACK_REFS, MAX_OPS, MIN_MATCH, MIN_REP_LESS, OP_COSTS, too_short};
use super::{MAX_LEN, TOK};
use crate::block::UltraSnap;
use crate::block::encode_ultra::{
    self, ENTRY, KEEP_MAX, OP_COST, Parser, STORED_MAX, Seq, Stats, rep_after,
};
use crate::dict::PhraseChains;
use crate::{Dict, EncodeOptions, Level};

/// The largest SIMD block that is parsed twice, to find the streams that are stored.
const TWO_PASS_MAX: usize = 16 << 10;
/// Samples of SAMPLE_SIZE bytes, one per SAMPLE_DIV*SAMPLE_SIZE bytes of a block of more than
/// SAMPLED bytes, decide whether it takes short matches, see sample_short.
const SAMPLE_SIZE: usize = 64 << 10;
const SAMPLE_DIV: usize = 16;
const SAMPLED: usize = 1 << 20;
/// Blocks of up to FALLBACK_ALL bytes always try fallback, see try_fallback.
const FALLBACK_ALL: usize = 1 << 20;

thread_local! {
    /// Go's `ultraBufs`: the blocks of the samples and of the fallback, kept after blocks of up
    /// to KEEP_MAX bytes.
    static BUFS: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

/// Encodes src to dst at LevelUltraSIMD with the state s and the options opts, the part of Go's
/// `encodeBlockSIMDDict` for it, and returns s and the size of the block, or 0. With d, src is the
/// content of d followed by the block. Sk gets what the parse that the block takes does; the
/// samples give it nothing.
pub(super) fn encode<Sk: Sink>(
    dst: &mut [u8],
    src: &[u8],
    d: Option<&Dict>,
    s: Box<Scratch>,
    opts: &EncodeOptions,
) -> (Box<Scratch>, usize) {
    let block = &src[d.map_or(0, Dict::content_size)..];
    // Smaller blocks gain less from short matches than their operations cost to decode. The
    // samples are parsed without the content.
    let (s, long) = if block.len() > SAMPLED {
        let (s, short) = sample_short(s, block, opts);
        (s, !short)
    } else {
        (s, true)
    };
    let (mut s, mut n) = run::<Sk>(dst, src, d, LEVEL_ULTRA, long, s, opts);
    if try_fallback(&mut s.c, block, n) {
        (s, n) = fallback::<Sk>(dst, src, d, n, s, opts);
    }
    if block.len() > KEEP_MAX {
        drop(BUFS.take());
    }
    (s, n)
}

/// Encodes src, after the content of d if set, to out at level with the state s, the options
/// opts and LevelUltraSIMD's free tables, without short matches if long, and returns s and the
/// size of the block.
fn run<Sk: Sink>(
    out: &mut [u8],
    src: &[u8],
    d: Option<&Dict>,
    level: i32,
    long: bool,
    s: Box<Scratch>,
    opts: &EncodeOptions,
) -> (Box<Scratch>, usize) {
    let mut e = Encoder::<Sk>::with_scratch(out, s);
    (e.free_tables, e.ultra_long, e.dict, e.opts) = (true, long, d, *opts);
    e.parse(src, level);
    let n = e.finish();
    (e.s, n)
}

/// Reports whether samples spread over src encode no larger with short matches than without.
/// Short matches help on binary data and can cost a little on text; deciding by samples gets
/// about what encoding the whole block both ways gets, for an eighth of the extra time. Smaller
/// samples decide worse: 16KB made some text 0.3% larger. The samples take the options opts. Go's
/// `ultraSampleShort`.
pub(super) fn sample_short(
    mut s: Box<Scratch>,
    src: &[u8],
    opts: &EncodeOptions,
) -> (Box<Scratch>, bool) {
    let mut b = BUFS.take();
    let k = (src.len() / (SAMPLE_DIV * SAMPLE_SIZE)).max(1);
    // As encode gives encode_block_simd.
    let n = SAMPLE_SIZE + 1;
    if b.len() < n {
        b.resize(n, 0);
    }
    let mut sizes = [0; 2];
    for i in 0..k {
        // Centered in k equal parts of the block.
        let at = (2 * i + 1) * src.len() / (2 * k) - SAMPLE_SIZE / 2;
        let smp = &src[at..at + SAMPLE_SIZE];
        for (size, long) in sizes.iter_mut().zip([false, true]) {
            let m;
            (s, m) = run::<()>(&mut b[..n], smp, None, LEVEL_ULTRA, long, s, opts);
            *size += if m == 0 { smp.len() } else { m };
        }
    }
    BUFS.set(b);
    (s, sizes[0] <= sizes[1])
}

/// Reports whether fallback can make the n bytes LevelUltraSIMD made of src smaller. On blocks of
/// more than FALLBACK_ALL bytes, Smallest's parse only won where Ultra's output was above 9/10 of
/// the order-0 entropy of src (few symbols without long matches) or below 1/32 of src (very
/// repetitive data), and running it everywhere cost 6-8% of the time. On smaller blocks it wins
/// on more kinds of data. Go's `ultraTryFallback`.
pub(super) fn try_fallback(c: &mut Coder, src: &[u8], n: usize) -> bool {
    if n == 0 || src.len() <= FALLBACK_ALL || n < src.len() / 32 {
        return true;
    }
    c.histogram(src, 256);
    // The order-0 entropy in 1/256 bits, in integers, as Go since minio/minlz#131: float math, which
    // Go may fuse into FMA on some platforms, could flip the decision.
    let mut h0 = src.len() as i64 * log2(src.len() as u64) as i64;
    for &f in c.hist.iter() {
        if f > 1 {
            h0 -= f as i64 * log2(f) as i64;
        }
    }
    // 8n > 0.9·h0/256
    80 * 256 * n as i64 > 9 * h0
}

/// Encodes src, after the content of d if set, with the parse of LevelSmallestSIMD and the free
/// tables of LevelUltraSIMD, and moves it to dst when it is smaller than the n bytes there. On
/// data of few symbols without long matches, such as hex or DNA, the adaptive prices can settle
/// on many short matches: at the prices they make, each is cheaper than its literals, but fewer
/// matches would cost less in total. Sk gets what the parse does if the block takes it. The parse
/// takes the options opts. Go's `ultraFallback`.
fn fallback<Sk: Sink>(
    dst: &mut [u8],
    src: &[u8],
    d: Option<&Dict>,
    n: usize,
    s: Box<Scratch>,
    opts: &EncodeOptions,
) -> (Box<Scratch>, usize) {
    let mut b = BUFS.take();
    if b.len() < dst.len() {
        b.resize(dst.len(), 0);
    }
    // The block may take the room of dst, no more.
    if Sk::ON {
        Sk::fork();
    }
    let (s, m) = run::<Sk>(&mut b[..dst.len()], src, d, LEVEL_SMALLEST, false, s, opts);
    let won = m > 0 && (n == 0 || m < n);
    if Sk::ON {
        Sk::join(won);
    }
    let n = if won {
        dst[..m].copy_from_slice(&b[..m]);
        m
    } else {
        n
    };
    BUFS.set(b);
    (s, n)
}

impl<'a, Sk: Sink> Encoder<'a, Sk> {
    /// Parses src for LevelUltraSIMD, from self.pos after the content of a dictionary, whose tree
    /// the parse copies, and with self.chains, with the entries of its phrase book.
    pub(super) fn encode_block_ultra(&mut self, src: &'a [u8]) {
        let mut u = encode_ultra::get();
        let snap = match self.dict {
            Some(d) if self.pos > 0 => d.ultra_snap(Level::UltraSimd, src),
            _ => (None, false),
        };
        let ph = self.chains;
        let short = !self.ultra_long;
        parse_simd(&mut u, src, self.pos, self.rep, snap, ph, short, &self.opts);
        self.emit_ultra(src, &u.seqs);
        encode_ultra::put(u, src.len());
    }

    /// Adds seqs, which start at self.pos, and the literals after them. Go's `ultraEmitSIMD`.
    pub(super) fn emit_ultra(&mut self, src: &'a [u8], seqs: &[Seq]) {
        // The literals of an operation start at lit, which a match left as literals doesn't move.
        let (mut lit, mut anchor) = (self.pos, self.pos);
        for q in seqs {
            let (ml, mut off) = (q.ml as usize, q.off as usize);
            let base = anchor + q.ll as usize;
            let lits = &src[lit..base];
            anchor = base + ml;
            if q.off & ENTRY != 0 {
                self.emit_entry_lits(lits, (q.off & !ENTRY) as usize, ml);
                lit = anchor;
                continue;
            }
            let mut n = ml;
            if off < MAX_LEN && n > 2 * MAX_LEN {
                n = MAX_LEN;
            }
            let mut rep = off == self.rep;
            if self.opts.near_align {
                // A moved match takes a new offset, so a later repeat of the parse codes its
                // offset.
                (off, rep) = self.align.choose(src, lit, base, off, n, rep);
            }
            if ml < self.min_match && (!rep || ml < self.min_rep)
                || self.min_near && !rep && too_short(ml, off)
                || rep && lits.is_empty() && ml < 4
            {
                // A repeat of the parse that is no longer one, or a match the parse took whole at
                // the end of its window, is shorter than min_match allows, so it stays literals.
                // So does a repeat without literals of under 4 bytes, which the parse doesn't
                // take, but a move can make: the offset it moved to repeats.
                continue;
            }
            if rep {
                self.emit_repeat_lits(lits, n);
            } else {
                self.emit_copy_lits(lits, off, n);
            }
            if self.opts.near_align {
                self.align.add(base, n, off);
            }
            if n < ml {
                self.emit_copy(rep_after(off, ml), ml - n);
                if self.opts.near_align {
                    self.align.add(base + n, ml - n, rep_after(off, ml));
                }
            }
            // A split match keeps the multiple of its offset when its last piece ends in a chunk
            // with no more bytes than operations: it can't take an operation of no bytes to set it
            // back.
            debug_assert!(
                self.rep == rep_after(off, ml) || self.pos - self.chunk_pos <= self.chunk_ops(),
                "ultra: repeat offset {}, parsed {}",
                self.rep,
                rep_after(off, ml)
            );
            lit = anchor;
        }
        if lit < src.len() {
            self.emit_literals(&src[lit..]);
        }
    }
}

/// Sets u.seqs to the sequences of src for a SIMD block, which starts at s0 with repeat offset r0,
/// after the content of a dictionary whose tree snap has, if set, and which takes the entries of
/// the phrase book of ph, if set (see `Parser::parse`). With short, the parse also takes repeats
/// of 1 byte and new offsets of 3, which pay on binary data: a byte at the repeat offset or 3
/// nearby bytes cost less than their literals. Each operation then costs OP_COST more, so only
/// those that save more than that are taken. The options o set the cost of an operation, the
/// largest offset and the shortest match. Go's `parseSIMD`.
#[allow(clippy::too_many_arguments)]
pub(super) fn parse_simd(
    u: &mut Parser,
    src: &[u8],
    s0: usize,
    r0: usize,
    snap: (Option<&UltraSnap>, bool),
    ph: Option<PhraseChains<'_>>,
    short: bool,
    o: &EncodeOptions,
) {
    (u.simd, u.min_rep, u.max_off) = (true, 2, src.len() - 1);
    (u.limit, u.min_match) = (
        BACK_REFS[o.back_ref as usize],
        MIN_MATCH[o.min_match as usize],
    );
    (u.min_rep_opt, u.min_near) = (u.min_match.saturating_sub(MIN_REP_LESS), o.min_match == 1);
    u.max_op = if o.max_len != 0 {
        MAX_OPS[o.max_len as usize]
    } else {
        0
    };
    u.st.max_op = u.max_op;
    (u.short, u.op_cost) = (short, (OP_COSTS[o.op_cost as usize] << 8) as isize);
    if short {
        (u.min_rep, u.op_cost) = (1, OP_COST + u.op_cost);
    }
    u.st.init(&src[s0..]);
    let n = src.len() - s0;
    if n > STORED_MAX && n <= TWO_PASS_MAX {
        // Streams of few values are stored, which the statistics don't know. A first parse finds
        // them, and its statistics start the second, as zstd's first block.
        let first = u.st;
        u.parse(src, s0, r0, snap, ph);
        u.st.stored = stored_streams(&u.st, &first);
        u.st.rescale();
    }
    u.parse(src, s0, r0, snap, ph);
}

/// Returns the stored bits of the operation streams whose values from first to cur put stores:
/// those without a table that codes them smaller, with free tables. Go's `ultraStoredStreams`.
fn stored_streams(cur: &Stats, first: &Stats) -> u8 {
    let mut h = [0u64; 256];
    let mut t = Table::default();
    let mut stored = 0;
    let streams: [(&[u32], &[u32]); 4] = [
        (&cur.tok, &first.tok),
        (&cur.ll, &first.ll),
        (&cur.off, &first.off),
        (&cur.esc, &first.esc),
    ];
    for (k, (c, f)) in streams.into_iter().enumerate() {
        h.fill(0);
        let mut n = 0;
        for ((h, &c), &f) in h.iter_mut().zip(c).zip(f) {
            *h = c.wrapping_sub(f) as u64;
            n += *h as usize;
        }
        let mut coded = false;
        if n > BLOCK_BITS / 7 {
            let mut syms = c.len();
            if k == TOK && h[136..syms].iter().all(|&v| v == 0) {
                // Without entries, the tables of type 2 (see Coder::put).
                syms = 136;
            }
            t.set_code(&h, syms);
            let (bits, ok) = t.cost(&h, syms);
            coded = ok && bits + 8 * t.n + BLOCK_BITS < 8 * n;
            if !coded {
                t.set_class(k, &h, syms);
                let (bits, ok) = t.cost(&h, syms);
                coded = ok && bits + 8 * t.n + BLOCK_BITS < 8 * n;
            }
        }
        if !coded {
            stored |= 1 << k;
        }
    }
    stored
}

#[cfg(test)]
mod tests {
    use super::{BUFS, KEEP_MAX};

    /// A thread keeps the buffer of the samples and the fallback after blocks of up to KEEP_MAX
    /// bytes only. The fallback runs on all of them, as zeros code below 1/32.
    #[test]
    #[cfg_attr(miri, ignore = "MiB tables")]
    fn keeps_small_buffers() {
        let src = vec![0; KEEP_MAX + 1];
        let mut dst = Vec::new();
        for (n, keep) in [(KEEP_MAX, true), (KEEP_MAX + 1, false)] {
            crate::encode(&mut dst, &src[..n], crate::Level::UltraSimd).unwrap();
            assert_eq!(BUFS.take().capacity() > 0, keep, "{n} bytes");
        }
    }
}
