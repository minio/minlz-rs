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

use std::cell::Cell;

use super::MAX_LEN;
use super::encode::{BLOCK_BITS, Coder, Encoder, LEVEL_SMALLEST, LEVEL_ULTRA, Scratch, Table};
use crate::block::UltraSnap;
use crate::block::encode_ultra::{
    self, KEEP_MAX, OP_COST, Parser, STORED_MAX, Seq, Stats, rep_after,
};
use crate::{Dict, Level};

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

/// Encodes src to dst at LevelUltraSIMD with the state s, the part of Go's
/// `encodeBlockSIMDDict` for it, and returns s and the size of the block, or 0. With d, src is the
/// content of d followed by the block.
pub(super) fn encode(
    dst: &mut [u8],
    src: &[u8],
    d: Option<&Dict>,
    s: Box<Scratch>,
) -> (Box<Scratch>, usize) {
    let block = &src[d.map_or(0, Dict::content_size)..];
    // Smaller blocks gain less from short matches than their operations cost to decode. The
    // samples are parsed without the content.
    let (s, long) = if block.len() > SAMPLED {
        let (s, short) = sample_short(s, block);
        (s, !short)
    } else {
        (s, true)
    };
    let (mut s, mut n) = run(dst, src, d, LEVEL_ULTRA, long, s);
    if try_fallback(&mut s.c, block, n) {
        (s, n) = fallback(dst, src, d, n, s);
    }
    if block.len() > KEEP_MAX {
        drop(BUFS.take());
    }
    (s, n)
}

/// Encodes src, after the content of d if set, to out at level with the state s and
/// LevelUltraSIMD's free tables, without short matches if long, and returns s and the size of
/// the block.
fn run(
    out: &mut [u8],
    src: &[u8],
    d: Option<&Dict>,
    level: i32,
    long: bool,
    s: Box<Scratch>,
) -> (Box<Scratch>, usize) {
    let mut e = Encoder::with_scratch(out, s);
    (e.free_tables, e.ultra_long, e.dict) = (true, long, d);
    e.parse(src, level);
    let n = e.finish();
    (e.s, n)
}

/// Reports whether samples spread over src encode no larger with short matches than without.
/// Short matches help on binary data and can cost a little on text; deciding by samples gets
/// about what encoding the whole block both ways gets, for an eighth of the extra time. Smaller
/// samples decide worse: 16KB made some text 0.3% larger. Go's `ultraSampleShort`.
pub(super) fn sample_short(mut s: Box<Scratch>, src: &[u8]) -> (Box<Scratch>, bool) {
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
            (s, m) = run(&mut b[..n], smp, None, LEVEL_ULTRA, long, s);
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
    let mut h0 = 0.0;
    for &f in c.hist.iter() {
        if f > 0 {
            h0 += f as f64 * go_log2(src.len() as f64 / f as f64);
        }
    }
    (8 * n) as f64 > 0.9 * h0
}

/// Encodes src, after the content of d if set, with the parse of LevelSmallestSIMD and the free
/// tables of LevelUltraSIMD, and moves it to dst when it is smaller than the n bytes there. On
/// data of few symbols without long matches, such as hex or DNA, the adaptive prices can settle
/// on many short matches: at the prices they make, each is cheaper than its literals, but fewer
/// matches would cost less in total. Go's `ultraFallback`.
fn fallback(
    dst: &mut [u8],
    src: &[u8],
    d: Option<&Dict>,
    n: usize,
    s: Box<Scratch>,
) -> (Box<Scratch>, usize) {
    let mut b = BUFS.take();
    if b.len() < dst.len() {
        b.resize(dst.len(), 0);
    }
    // The block may take the room of dst, no more.
    let (s, m) = run(&mut b[..dst.len()], src, d, LEVEL_SMALLEST, false, s);
    let n = if m > 0 && (n == 0 || m < n) {
        dst[..m].copy_from_slice(&b[..m]);
        m
    } else {
        n
    };
    BUFS.set(b);
    (s, n)
}

/// Go's `math.Log2` of x >= 1, bit for bit, as amd64 computes it: its assembly `Log` does the
/// operations of Go's `log`. The fallback gate compares with it, and `f64::log2` is the platform's
/// libm, which may round differently. Go on arm64 fuses the multiply-adds of `log` and `log2`,
/// which Rust doesn't, so its last bits can differ from this.
fn go_log2(x: f64) -> f64 {
    let (frac, exp) = frexp(x);
    // Make sure exact powers of two give an exact answer.
    if frac == 0.5 {
        return (exp - 1) as f64;
    }
    go_log(frac) * std::f64::consts::LOG2_E + exp as f64
}

/// Go's `math.Log` of a normal x > 0: FreeBSD's `e_log.c`.
fn go_log(x: f64) -> f64 {
    let ln2_hi = f64::from_bits(0x3fe62e42fee00000);
    let ln2_lo = f64::from_bits(0x3dea39ef35793c76);
    let l1 = f64::from_bits(0x3fe5555555555593);
    let l2 = f64::from_bits(0x3fd999999997fa04);
    let l3 = f64::from_bits(0x3fd2492494229359);
    let l4 = f64::from_bits(0x3fcc71c51d8e78af);
    let l5 = f64::from_bits(0x3fc7466496cb03de);
    let l6 = f64::from_bits(0x3fc39a09d078c69f);
    let l7 = f64::from_bits(0x3fc2f112df3e5244);

    let (mut f1, mut ki) = frexp(x);
    if f1 < std::f64::consts::FRAC_1_SQRT_2 {
        f1 *= 2.0;
        ki -= 1;
    }
    let f = f1 - 1.0;
    let k = ki as f64;

    let s = f / (2.0 + f);
    let s2 = s * s;
    let s4 = s2 * s2;
    let t1 = s2 * (l1 + s4 * (l3 + s4 * (l5 + s4 * l7)));
    let t2 = s4 * (l2 + s4 * (l4 + s4 * l6));
    let r = t1 + t2;
    let hfsq = 0.5 * f * f;
    k * ln2_hi - ((hfsq - (s * (hfsq + r) + k * ln2_lo)) - f)
}

/// Go's `math.Frexp` of a normal x > 0: x = frac * 2^exp, with frac in [0.5, 1).
fn frexp(x: f64) -> (f64, i64) {
    const MASK: u64 = 0x7ff << 52;
    let b = x.to_bits();
    let exp = ((b & MASK) >> 52) as i64 - 1022;
    (f64::from_bits(b & !MASK | 1022 << 52), exp)
}

impl<'a> Encoder<'a> {
    /// Parses src for LevelUltraSIMD, from self.pos after the content of a dictionary, whose tree
    /// the parse copies.
    // Type 4: with a phrase book, Go's parse also takes its entries.
    pub(super) fn encode_block_ultra(&mut self, src: &'a [u8]) {
        let mut u = encode_ultra::get();
        let snap = match self.dict {
            Some(d) if self.pos > 0 => d.ultra_snap(Level::UltraSimd, src),
            _ => (None, false),
        };
        parse_simd(&mut u, src, self.pos, self.rep, snap, !self.ultra_long);
        self.emit_ultra(src, &u.seqs);
        encode_ultra::put(u, src.len());
    }

    /// Adds seqs, which start at self.pos, and the literals after them. Go's `ultraEmitSIMD`.
    pub(super) fn emit_ultra(&mut self, src: &'a [u8], seqs: &[Seq]) {
        let mut anchor = self.pos;
        for q in seqs {
            let (ml, off) = (q.ml as usize, q.off as usize);
            let lits = &src[anchor..anchor + q.ll as usize];
            let mut n = ml;
            if off < MAX_LEN && n > 2 * MAX_LEN {
                n = MAX_LEN;
            }
            debug_assert!(
                off != self.rep || q.ll > 0 || ml >= 4,
                "ultra: repeat of {ml} bytes without literals"
            );
            if off == self.rep {
                self.emit_repeat_lits(lits, n);
            } else {
                self.emit_copy_lits(lits, off, n);
            }
            if n < ml {
                self.emit_copy(rep_after(off, ml), ml - n);
            }
            debug_assert_eq!(self.rep, rep_after(off, ml), "ultra: repeat offset");
            anchor += lits.len() + ml;
        }
        if anchor < src.len() {
            self.emit_literals(&src[anchor..]);
        }
    }
}

/// Sets u.seqs to the sequences of src for a SIMD block, which starts at s0 with repeat offset r0,
/// after the content of a dictionary whose tree snap has, if set (see `Parser::parse`). With
/// short, the parse also takes repeats of 1 byte and new offsets of 3, which pay on binary data: a
/// byte at the repeat offset or 3 nearby bytes cost less than their literals. Each operation then
/// costs OP_COST more, so only those that save more than that are taken. Go's `parseSIMD`.
pub(super) fn parse_simd(
    u: &mut Parser,
    src: &[u8],
    s0: usize,
    r0: usize,
    snap: (Option<&UltraSnap>, bool),
    short: bool,
) {
    (u.simd, u.min_rep, u.max_off) = (true, 2, src.len() - 1);
    (u.short, u.op_cost) = (short, 0);
    if short {
        (u.min_rep, u.op_cost) = (1, OP_COST);
    }
    u.st.init(&src[s0..]);
    let n = src.len() - s0;
    if n > STORED_MAX && n <= TWO_PASS_MAX {
        // Streams of few values are stored, which the statistics don't know. A first parse finds
        // them, and its statistics start the second, as zstd's first block.
        let first = u.st;
        u.parse(src, s0, r0, snap);
        u.st.stored = stored_streams(&u.st, &first);
        u.st.rescale();
    }
    u.parse(src, s0, r0, snap);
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
            let syms = c.len();
            t.set_code(k, &h);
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
    use super::{BUFS, KEEP_MAX, go_log2};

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

    /// go_log2 is Go's `math.Log2` on amd64 bit for bit: the FNV-1a hash of the bits of
    /// `Log2(n/c)` for 200000 block sizes n and counts c, and a few values, from Go 1.26.1 amd64.
    #[test]
    #[cfg_attr(miri, ignore = "200000 logarithms")]
    fn go_log2_matches_go() {
        let (mut h, mut x) = (0xcbf29ce484222325u64, 1u64);
        for i in 0..200000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let n = 1 + x % (8 << 20);
            let c = 1 + (x >> 23) % if i % 3 == 0 { n.min(4096) } else { n };
            let v = go_log2(n as f64 / c as f64).to_bits();
            for k in 0..8 {
                h ^= v >> (8 * k) & 0xff;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        assert_eq!(h, 0x2c14ad9b2f16f4d4);
        for (x, want) in [
            (1.0, 0),
            (2.0, 0x3ff0000000000000),
            (3.0, 0x3ff95c01a39fbd69),
            (1.5, 0x3fe2b803473f7ad2),
            (8388608.0 / 3.0, 0x40356a3fe5c60429),
            (8388608.0 / 8388607.0, 0x3e8715477c400000),
            (1e6 / 7.0, 0x40311fcc7730ba0f),
        ] {
            assert_eq!(go_log2(x).to_bits(), want, "{x}");
        }
    }
}
