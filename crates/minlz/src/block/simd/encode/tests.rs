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

//! Ports of the SIMD encoder tests of Go's `encode_test.go`, of the Go parser part of
//! TestSIMDParseAsmBounds (`encode-simd_asm_test.go`), and of FuzzEncodingBlocks' seed run
//! (`fuzz_test.go`). Blocks round trip through `decode` and the strict reference decoder. Go's
//! asm parser tiers (simdEncTiers) have no Rust counterpart.

use super::super::parse_better::better_max_off;
use super::super::parse_ultra::{parse_simd, sample_short, try_fallback};
use super::super::{STORED, rvarint, simd_header};
use super::*;
use crate::block::encode_ultra::{MAX_PRICE, Match, Opt, Parser, Seq, Stats, rep_after};
use crate::block::format::get_uvarint;
use crate::block::{
    Level, append_encoded, decode, decoded_len, encode, max_encoded_len, try_encode,
};
use crate::reference::{SimdWalker, decode_simd_block_strict, walk_simd_block};

/// Go's simdLevels.
pub(super) const LEVELS: [i32; 8] = [
    LEVEL_SUPER_FAST,
    LEVEL_FASTEST,
    LEVEL_BALANCED,
    LEVEL_SMALLEST,
    LEVEL_ULTRA,
    LEVEL_SUPER_FAST | LEVEL_DELTA,
    LEVEL_FASTEST | LEVEL_DELTA,
    LEVEL_BALANCED | LEVEL_DELTA,
];

/// SplitMix64.
pub(super) struct Rng(pub(super) u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub(super) fn intn(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn exp_f64(&mut self) -> f64 {
        -(1.0 - self.f64()).ln()
    }

    /// Returns n random bytes (Go's `genEncRandom`).
    pub(super) fn random(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }

    /// Returns size bytes of random words (Go's `genEncText`).
    pub(super) fn text(&mut self, size: usize) -> Vec<u8> {
        const WORDS: [&str; 15] = [
            "lorem",
            "ipsum",
            "dolor",
            "sit",
            "amet",
            "consectetur",
            "adipiscing",
            "elit",
            "sed",
            "do",
            "eiusmod",
            "tempor",
            "incididunt",
            "ut",
            "labore",
        ];
        let mut out = Vec::with_capacity(size + 16);
        while out.len() < size {
            out.extend_from_slice(WORDS[self.intn(WORDS.len())].as_bytes());
            out.push(b' ');
        }
        out.truncate(size);
        out
    }

    /// Alternates incompressible and compressible runs (Go's `genEncMixed`).
    pub(super) fn mixed(&mut self, size: usize) -> Vec<u8> {
        const RUN: usize = 4 << 10;
        let pattern = b"the quick brown fox jumps over the lazy dog. ";
        let mut out = Vec::new();
        while out.len() < size {
            out.extend_from_slice(&self.random(RUN));
            out.extend(pattern.iter().cycle().take(RUN));
        }
        out.truncate(size);
        out
    }

    /// Returns n bytes of runs of length bytes of one value, which differs from the run before
    /// (Go's `simdRuns`).
    fn runs(&mut self, length: usize, n: usize) -> Vec<u8> {
        let mut b: Vec<u8> = Vec::with_capacity(n + length);
        while b.len() < n {
            let mut c = self.intn(255) as u8;
            if let Some(&l) = b.last()
                && c >= l
            {
                c += 1;
            }
            b.extend(std::iter::repeat_n(c, length));
        }
        b.truncate(n);
        b
    }
}

fn testdata(name: &str) -> Vec<u8> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
    std::fs::read(p.join(name)).unwrap()
}

pub(super) fn twain() -> Vec<u8> {
    testdata("Mark.Twain-Tom.Sawyer.txt")
}

/// The files of testdata/bench (or $MINLZ_TESTDATA/bench), when present.
fn bench_files() -> Vec<(String, Vec<u8>)> {
    let dir = std::env::var_os("MINLZ_TESTDATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata"))
        .join("bench");
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    rd.flatten()
        .map(|e| (e.file_name().into_string().unwrap(), e.path()))
        .filter(|(n, _)| !n.ends_with(".partial") && !n.ends_with(".jpeg"))
        .map(|(n, p)| (n, std::fs::read(p).unwrap()))
        .collect()
}

pub(super) fn level(l: i32) -> Level {
    Level::try_from(l).unwrap()
}

/// Returns src, or its first 64 KiB for LevelUltraSIMD, which is too slow for larger inputs in
/// these tests (Go's `simdTestCut`, with `-short`).
fn cut(src: &[u8], l: i32) -> &[u8] {
    if l == LEVEL_ULTRA {
        return &src[..src.len().min(64 << 10)];
    }
    src
}

fn encode_level(src: &[u8], l: i32) -> Vec<u8> {
    let mut dst = Vec::new();
    encode(&mut dst, src, level(l)).unwrap();
    dst
}

pub(super) fn is_simd(b: &[u8]) -> bool {
    b.len() > 1 && get_uvarint(&b[1..]).is_some_and(|(v, _)| v >> 24 == BLOCK_TYPE)
}

/// Decodes a block of encode with decode, and a SIMD block also with the strict reference
/// decoder, which must agree.
fn decode_block(b: &[u8]) -> Result<Vec<u8>, String> {
    let mut d = Vec::new();
    decode(&mut d, b).map_err(|e| format!("decode: {e}"))?;
    if is_simd(b) && decode_simd_block_strict(b)? != d {
        return Err("decode and the reference decoder differ".into());
    }
    Ok(d)
}

/// encode with the test knobs k.
fn encode_knobs(src: &[u8], l: i32, k: Knobs) -> Vec<u8> {
    let mut dst = vec![0; max_encoded_len(src.len()).unwrap()];
    let mut e = Encoder::new(&mut dst[1..]);
    e.knobs = k;
    let n = if src.len() > MIN_SAVING {
        e.parse(src, l);
        e.finish()
    } else {
        0
    };
    if n == 0 {
        return [&[0, 0], src].concat();
    }
    dst.truncate(1 + n);
    dst
}

impl<'a> Encoder<'a> {
    pub(super) fn new(out: &'a mut [u8]) -> Self {
        Self::with_scratch(out, Scratch::new())
    }
}

/// Calls f with the flags of each chunk of block b.
pub(super) fn chunk_flags(b: &[u8], f: impl FnMut(u8)) {
    struct W<F>(F);
    impl<F: FnMut(u8)> SimdWalker for W<F> {
        fn chunk(&mut self, flags: u8, _: usize) {
            (self.0)(flags);
        }
    }
    walk_simd_block(b, &mut W(f)).unwrap();
}

/// Adds the entry modes of the streams of SIMD block b to modes, with the literals as LITS, and how
/// many chunks have each chunk flag to flags (Go's `simdTestStats`).
fn test_stats(b: &[u8], modes: &mut [[usize; 8]; LITS + 1], flags: &mut [usize; 2]) {
    let (_, body) = simd_header(&b[1..]).unwrap();
    let body = &body[1..];
    let mut entry = |tab: &[u8], k: usize| -> usize {
        let (e, n) = get_uvarint(tab).unwrap();
        let mode = (e & 7) as usize;
        modes[k][mode] += 1;
        n + match mode {
            CODE_LENS => CODE_BYTES[k],
            DELTA_LENS => LAYOUTS[DELTA].n.div_ceil(2),
            CLASS_LENS if k == TOK => 11,
            CLASS_LENS => LAYOUTS[k].n.div_ceil(2),
            _ => 0,
        }
    };
    let table = |sec: &[u8]| -> Vec<u8> {
        let (size, n) = rvarint(sec).unwrap();
        sec[sec.len() - n - size as usize..sec.len() - n].to_vec()
    };
    let (lz, n) = rvarint(body).unwrap();
    let lz = lz as usize;
    let tab = table(&body[lz..body.len() - n]);
    let mut t = &tab[..];
    while !t.is_empty() {
        t = &t[entry(t, LITS)..];
    }
    if lz == 0 {
        return;
    }
    let tab = table(&body[..lz]);
    let mut t = &tab[..];
    while !t.is_empty() {
        for (i, f) in flags.iter_mut().enumerate() {
            *f += (t[0] >> i) as usize & 1;
        }
        t = &t[1..];
        for k in 0..LITS {
            t = &t[entry(t, k)..];
        }
        t = &t[get_uvarint(t).unwrap().1..];
    }
}

/// Every level round-trips short inputs, from just over MIN_SAVING bytes, and so does LevelUltra,
/// whose parser LevelUltraSIMD shares. The other encoder tests skip Miri, so this is what checks
/// the parsers' unchecked loads there.
#[test]
fn simd_encode_short() {
    let mut src = [
        Rng(5).text(2 << 10),
        Rng(6).runs(9, 600),
        Rng(7).random(300),
    ]
    .concat();
    src.extend_from_within(100..900);
    for n in [MIN_SAVING + 1, MIN_SAVING + 9, 700, src.len()] {
        for l in LEVELS.into_iter().chain([8]) {
            // Under Miri, the ultra levels take one size, for the code around their parser:
            // ultra_match_to_end checks the parser, whose Miri time grows with the input.
            if cfg!(miri) && (l == 8 || l == LEVEL_ULTRA) && n != 700 {
                continue;
            }
            let b = encode_level(&src[..n], l);
            assert!(
                decode_block(&b).unwrap() == src[..n],
                "level {l}, {n} bytes"
            );
        }
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "Miri adds error to log2, so exact powers of two round up"
)]
fn tables_match_go_formulas() {
    for (k, &n) in CODE_BYTES.iter().enumerate() {
        assert_eq!(
            MAX_ENTROPY[k],
            (256.0 * ((2 * n) as f64).log2()).ceil() as usize
        );
    }
    for (i, &v) in LOG2_FRAC.iter().enumerate() {
        assert_eq!(v, (256.0 * (1.0 + i as f64 / 256.0).log2()).round() as u8);
    }
    for (k, &n) in CLASS_BYTES.iter().enumerate() {
        let classes = if k == TOK { 22 } else { LAYOUTS[k].n };
        assert_eq!(n, classes.div_ceil(2));
    }
}

/// The example of SPEC_SIMD.md 4.4: offsets 78 and 33 are symbols 33 and 24, with the offset
/// bits 0E.
#[test]
fn simd_encode_offset_bits_example() {
    let mut out = [0; 64];
    let mut e = Encoder::new(&mut out);
    for off in [78, 33] {
        let bits = e.put_offset(off);
        e.put_bits(bits);
    }
    assert_eq!(e.s.offc[..2], [33, 24], "offset symbols");
    assert_eq!((e.s.raw[0], e.nacc), (0x0e, 5), "offset bits");
}

/// TestSIMDEncode
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode() {
    let mut rng = Rng(1);
    let n = 3 << 20;
    let mut period =
        |p: usize| -> Vec<u8> { rng.random(p).iter().copied().cycle().take(n).collect() };
    let (p3, p100) = (period(3), period(100));
    let mut rng = Rng(2);
    // records changes a few bytes of each record a little, which delta literals code well.
    let mut records = |n: usize| -> Vec<u8> {
        let mut rec = rng.random(64);
        let mut b = Vec::new();
        while b.len() < n {
            for _ in 0..4 {
                let i = rng.intn(rec.len());
                rec[i] = rec[i].wrapping_add(rng.intn(5) as u8).wrapping_sub(2);
            }
            b.extend_from_slice(&rec);
        }
        b
    };
    let (rec, rec16) = (records(n), records(16 << 10));
    let text = twain();
    let tom: Vec<u8> = text.iter().copied().cycle().take(n).collect();
    let mut rng = Rng(3);
    let mut inputs = vec![
        ("zeros-1k".to_string(), vec![0; 1024]),
        ("zeros".into(), vec![0; n]),
        ("text-2k".into(), text[..2048].to_vec()),
        ("tom-64k".into(), tom[..64 << 10].to_vec()),
        ("tom-64k+1".into(), tom[..(64 << 10) + 1].to_vec()),
        ("tom-sawyer".into(), tom.clone()),
        ("words".into(), rng.text(n)),
        ("mixed".into(), rng.mixed(n)),
        ("period-3".into(), p3),
        ("period-100".into(), p100),
        ("records".into(), rec),
        ("records-16k".into(), rec16),
    ];
    inputs.extend(bench_files());
    let mut modes = [[0; 8]; LITS + 1];
    let mut flags = [0; 2];
    for (name, src) in &inputs {
        for l in LEVELS {
            let src = cut(src, l);
            let enc = encode_level(src, l);
            assert!(
                decode_block(&enc).as_deref() == Ok(src),
                "{name} level {l}: roundtrip mismatch"
            );
            if !is_simd(&enc) {
                // Delta literals can make small inputs incompressible.
                assert!(l & LEVEL_DELTA != 0, "{name} level {l}: not a SIMD block");
                continue;
            }
            let mut t = Vec::new();
            assert!(
                try_encode(&mut t, src, level(l)).unwrap() && t == enc,
                "{name} level {l}: try_encode mismatch"
            );
            let mut app = vec![1];
            append_encoded(&mut app, src, level(l)).unwrap();
            assert!(
                app[1..] == enc[..],
                "{name} level {l}: append_encoded mismatch"
            );
            test_stats(&enc, &mut modes, &mut flags);
        }
    }
    for m in 0..=DELTA_LENS {
        assert!(
            modes.iter().any(|s| s[m] > 0),
            "mode {m} not used: {modes:?}"
        );
    }
    assert!(
        flags[0] > 0 && flags[1] > 0,
        "chunk flags not used: {flags:?}"
    );
}

/// Go's int levels convert to Level and back; all other ints are invalid.
#[test]
fn level_ints() {
    for l in -2..=300 {
        let valid = matches!(l, -1 | 1..=9 | 260..=262);
        match Level::try_from(l) {
            Ok(v) => assert!(valid && i32::from(v) == l, "level {l}"),
            Err(e) => assert!(!valid && e == crate::Error::InvalidLevel, "level {l}"),
        }
    }
}

/// Scratch::new builds the Scratch on the stack before boxing it, three copies deep in debug
/// builds, so its large members must live behind their own boxes.
#[test]
fn scratch_is_small() {
    assert!(
        size_of::<Scratch>() <= 1024,
        "Scratch is {} bytes",
        size_of::<Scratch>()
    );
}

/// Blocks don't depend on what the thread's pooled encoder and tables coded before: Go's pool
/// can hand out a new encoder at any time.
#[test]
#[cfg_attr(miri, ignore)]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn simd_encode_reuse() {
    let mut rng = Rng(1);
    let inputs = [
        rng.text(100_000),
        rng.mixed(300_000),
        vec![0; 70_000],
        Rng(2).runs(3, 50_000),
    ];
    let cases: Vec<_> = inputs
        .iter()
        .flat_map(|src| LEVELS.map(|l| (src, l)))
        .collect();
    let fresh: Vec<Vec<u8>> = cases
        .iter()
        .map(|&(src, l)| {
            let src = src.clone();
            std::thread::spawn(move || encode_level(&src, l))
                .join()
                .unwrap()
        })
        .collect();
    for (&(src, l), want) in cases.iter().zip(&fresh).rev() {
        assert!(
            encode_level(src, l) == *want,
            "level {l}, {} bytes: differs from a fresh thread's block",
            src.len()
        );
    }
}

/// TestSIMDEncodeRoom checks that blocks don't depend on spare room in dst, and save the level's
/// minimum. Skewed random bytes code close to the size limits of the levels.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_room() {
    let mut rng = Rng(1);
    let mut big = vec![0; max_encoded_len(16 << 10).unwrap() + (64 << 10)];
    for size in [1 << 10, 4 << 10, 16 << 10] {
        let mut tight = vec![0; max_encoded_len(size).unwrap() - 1];
        let mut p = 0.01;
        while p < 0.08 {
            let src: Vec<u8> = (0..size)
                .map(|_| (rng.exp_f64() / p).min(255.0) as u8)
                .collect();
            for l in LEVELS {
                let n = encode_block_simd(&mut tight, &src, l, &EncodeOptions::new());
                let m = encode_block_simd(&mut big, &src, l, &EncodeOptions::new());
                assert!(
                    m == n && big[..m] == tight[..n],
                    "size {size} p {p:.3} level {l}: {m} bytes with spare room, {n} without"
                );
                let save = match l & !LEVEL_DELTA {
                    LEVEL_SUPER_FAST => MIN_SAVING.max(size / 8),
                    LEVEL_FASTEST | LEVEL_BALANCED => MIN_SAVING.max(size / 32),
                    _ => MIN_SAVING,
                };
                assert!(
                    n == 0 || size - n >= save,
                    "size {size} p {p:.3} level {l}: block of {n} bytes saves less than {save}"
                );
            }
            p += 0.002;
        }
    }
}

/// TestSIMDEncodeMaxChunks checks that a block fails when it would have more than MAX_CHUNKS
/// chunks. The parsers can't reach that, so this ends chunks early.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_max_chunks() {
    let src = vec![0u8; 8 << 10];
    for n in [MAX_CHUNKS, MAX_CHUNKS + 1] {
        let mut dst = vec![0; max_encoded_len(src.len()).unwrap()];
        let mut e = Encoder::new(&mut dst[1..]);
        e.reset(&src, 0, 0);
        e.emit_copy_lits(&src[..1], 1, MAX_LEN);
        e.end_chunk();
        for _ in 0..n - 1 {
            e.emit_repeat_lits(&[], MAX_LEN);
            e.end_chunk();
        }
        e.emit_literals(&src[e.pos..]);
        let size = e.finish();
        assert_eq!(
            size > 0,
            n <= MAX_CHUNKS,
            "{n} chunks: block of {size} bytes"
        );
        if size > 0 {
            assert_eq!(decode_simd_block_strict(&dst[..1 + size]), Ok(src.clone()));
        }
    }
}

/// TestSIMDEncodeMaxLitBlocks: LevelSmallestSIMD writes at most MAX_LIT_BLOCKS literal blocks:
/// when its cuts on segments take more, it cuts each run into equal blocks, as the other levels do.
/// The parsers can't reach that with chunks of CHUNK_OPS, so this sets the runs.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_max_lit_blocks() {
    // Segments alternate between two sets of 4 values, so a split by size cuts where they change.
    let mut rng = Rng(1);
    let src: Vec<u8> = (0..crate::MAX_BLOCK_SIZE)
        .map(|i| (i / LIT_SEG % 2 * 4 + rng.intn(4)) as u8)
        .collect();
    let mut dst = vec![0; max_encoded_len(src.len()).unwrap()];
    let mut e = Encoder::new(&mut dst[1..]);
    e.split_lits = true;
    e.reset(&src, 0, 0);
    e.emit_literals(&src);
    // Runs of 1.5 segments take 2 blocks each. They stay plain: delta runs read the plain
    // literals, as dlits is 0, and no chunk has the delta flag.
    e.s.switches
        .extend((LIT_SEG * 3 / 2..src.len()).step_by(LIT_SEG * 3 / 2));
    let size = e.finish();
    assert!(size > 0, "block failed");
    let mut split = LitSplit::default();
    let mut start = 0;
    for &end in &e.s.switches {
        split.split(&src[start..end], start, TABLE_BITS);
        start = end;
    }
    assert!(
        split.cuts.len() > MAX_LIT_BLOCKS,
        "split by size takes {} literal blocks",
        split.cuts.len()
    );
    let mut got = Vec::new();
    decode(&mut got, &dst[..1 + size]).unwrap();
    assert!(got == src, "decode mismatch");
    crate::reference::decode_simd_block(&dst[..1 + size]).expect("reference");
}

/// lit_blocks keeps the cuts on segments of runs that take MAX_LIT_BLOCKS blocks, and cuts runs
/// that would take more into equal blocks.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_lit_blocks_max() {
    let mut rng = Rng(1);
    let mut split = LitSplit::default();
    for (last, want) in [
        (147 * LIT_SEG + 2400, MAX_LIT_BLOCKS),
        (148 * LIT_SEG + 2400, 72 + 38 + 19),
    ] {
        // 7-bit literals, inverted on odd segments of each run, so the DP cuts every segment.
        let (mut lits, mut ends) = (Vec::new(), Vec::new());
        for n in [575 * LIT_SEG + 2739, 299 * LIT_SEG + 2413, last] {
            lits.extend((0..n).map(|i| {
                let b = rng.next() as u8 & 0x7f;
                if i / LIT_SEG % 2 == 1 { !b } else { b }
            }));
            ends.push(lits.len());
        }
        let cuts = split.lit_blocks(true, [&lits, &lits], &ends, TABLE_BITS);
        assert!(
            cuts.len() - 1 == want
                && ends.iter().all(|e| cuts.contains(e))
                && cuts
                    .windows(2)
                    .all(|c| c[1] - c[0] <= pivco::MAX_BLOCK_SIZE),
            "last run of {last}: {} blocks, want {want}",
            cuts.len() - 1
        );
    }
}

/// TestSIMDEncodeOps decodes encoded blocks with the strict reference decoder, which also checks
/// the no-overlap flags.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_ops() {
    let mut rng = Rng(1);
    let five = rng.random(5);
    let inputs = [
        vec![0; 100000],
        twain(),
        rng.text(300000),
        rng.mixed(300000),
        five.repeat(50000),
    ];
    for (i, src) in inputs.iter().enumerate() {
        for l in LEVELS {
            let src = cut(src, l);
            let enc = encode_level(src, l);
            assert!(
                decode_block(&enc).as_deref() == Ok(src),
                "input {i} level {l}"
            );
        }
    }
}

/// TestSIMDEncodeNoOverlap checks that with the no_overlap knob, every chunk has the no-overlap
/// flag, and no match relies on it to raise its offset. It also checks the long_runs knob.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_no_overlap() {
    let mut rng = Rng(1);
    let mut inputs = vec![
        vec![0; 100000],
        twain(),
        rng.text(300000),
        rng.mixed(300000),
    ];
    // Runs of every period up to 40, and of several lengths, between random bytes.
    for p in 1..=40 {
        let mut b = Vec::new();
        for n in [p, p + 1, 2 * p, 3 * p + 1, 33, 64, 100, 289, 1000] {
            b.extend_from_slice(&rng.random(p));
            for _ in 0..n {
                b.push(b[b.len() - p]);
            }
            b.extend_from_slice(&rng.random(3));
        }
        inputs.push(b.repeat(4));
    }
    for (no_overlap, long_runs) in [(false, false), (true, false), (false, true), (true, true)] {
        let k = Knobs {
            no_overlap,
            long_runs,
            ..Knobs::default()
        };
        for (i, src) in inputs.iter().enumerate() {
            for l in LEVELS {
                let src = cut(src, l);
                let enc = encode_knobs(src, l, k);
                if !is_simd(&enc) {
                    continue;
                }
                let id = format!("knobs {no_overlap} {long_runs} input {i} level {l}");
                assert!(decode_simd_block_strict(&enc).as_deref() == Ok(src), "{id}");
                chunk_flags(&enc, |f| {
                    assert!(
                        f & 2 != 0 || !no_overlap,
                        "{id}: chunk without the no-overlap flag"
                    );
                });
            }
        }
    }
}

/// TestSIMDEncodeSplitChunkEnd checks that a split that ends a chunk before its last operation
/// sets no repeat offset after it: the next chunk would output fewer bytes than it has operations.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_split_chunk_end() {
    let src = vec![b'a'; CHUNK_OPS + 20];
    let mut out = vec![0; 2 * src.len() + (1 << 16)];
    let mut e = Encoder::new(&mut out[1..]);
    e.reset(&src, 0, 0);
    (e.out.limit, e.no_overlap, e.split_below) = (isize::MAX / 2, true, MAX_LEN);
    e.emit_copy_lits(&src[..1], 1, 1);
    for _ in 0..CHUNK_OPS - 3 {
        e.emit_repeat_lits(&[], 1);
    }
    // Operations of 1, 2 and 1 bytes, the chunk ending after the second.
    e.emit_repeat_lits(&[], 4);
    assert!(
        e.chunks == 1 && e.n_tok == 1,
        "{} chunks, {} operations",
        e.chunks,
        e.n_tok
    );
    e.emit_literals(&src[e.pos..]);
    e.end_chunk();
    let n = e.finish();
    assert_eq!(decode_simd_block_strict(&out[..1 + n]), Ok(src));
}

/// The state of an Encoder after a block is parsed, and the block (Go's `simdParseResult`).
struct ParseResult {
    chunks: usize,
    size: usize,
    lits: Vec<u8>,
    block: Vec<u8>,
}

/// Parses src with the SuperFast parser, encode_fast_block_64k if k64, as parse does but without
/// the size limit (Go's `simdParseRun`). The block starts with a zero byte.
fn parse_run(src: &[u8], k64: bool, no_overlap: bool, budget: bool) -> ParseResult {
    let mut out = vec![0; 1 + 2 * src.len() + (1 << 16)];
    let mut e = Encoder::new(&mut out[1..]);
    (e.split_lits, e.fast_code, e.no_overlap, e.budget) = (false, 1, no_overlap, budget);
    e.reset(src, 0, 0);
    e.out.limit = isize::MAX / 2;
    if k64 {
        e.encode_fast_block_64k(src);
    } else {
        e.encode_fast_block(src);
    }
    if e.n_tok > 0 {
        e.end_chunk();
    }
    let lits = [&e.s.buf[..e.n_lits], e.tail].concat();
    let chunks = e.chunks;
    let size = e.finish();
    out.truncate(1 + size);
    ParseResult {
        chunks,
        size,
        lits,
        block: out,
    }
}

/// TestSIMDEncodeSplitBudget checks that the split of LevelSuperFastSIMD keeps the parse of its
/// parsers, and that its budget keeps short runs within 5% of the size without the split, and
/// lets sparse runs split.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_split_budget() {
    let mut rng = Rng(1);
    // Gaps of zeros after a random byte.
    let mut sparse = |gap: usize, n: usize| -> Vec<u8> {
        let mut b = Vec::with_capacity(n + gap + 1);
        while b.len() < n {
            b.push(1 + rng.intn(255) as u8);
            b.resize(b.len() + gap, 0);
        }
        b.truncate(n);
        b
    };
    let sparse24 = sparse(24, 1 << 20);
    let mut rng = Rng(2);
    let (runs6, runs9, small) = (
        rng.runs(6, 1 << 20),
        rng.runs(9, 1 << 20),
        rng.runs(9, 16 << 10),
    );
    // Chunks that the short runs stop splitting, then one of long runs, whose split saves
    // operations.
    let runs_long = [rng.runs(9, 256 << 10), rng.runs(2000, 2 << 20)].concat();
    // name, src, the budget stops the split, every chunk is split, fewer operations than a chunk
    // holds so no split ends one, the last chunk is split.
    let inputs = [
        ("runs-6", runs6, true, false, false, false),
        ("runs-9", runs9, true, false, false, false),
        ("runs-9-small", small, true, false, true, false),
        ("sparse-24", sparse24, false, true, false, true),
        ("text", twain(), false, false, true, false),
        ("runs-long", runs_long, false, false, false, true),
    ];
    for (parser, k64, max) in [
        ("SuperFast", false, crate::MAX_BLOCK_SIZE),
        ("SuperFast64K", true, 64 << 10),
    ] {
        for (name, src, short, all_split, same_parse, last_split) in &inputs {
            let src = &src[..src.len().min(max)];
            let b = parse_run(src, k64, true, true);
            let g = parse_run(src, k64, false, false);
            let a = parse_run(src, k64, true, false);
            assert!(
                !same_parse || b.lits == g.lits && a.lits == g.lits,
                "{parser} {name}: the split changes the parse"
            );
            let (mut flagged, mut last) = (0, 0);
            chunk_flags(&b.block, |f| {
                flagged += (f >> 1) as usize & 1;
                last = f;
            });
            assert!(
                !short || b.size <= g.size + g.size / 20 && 3 * b.size <= 2 * a.size,
                "{parser} {name}: {} bytes, {} without the split, {} without the budget",
                b.size,
                g.size,
                a.size
            );
            assert!(
                !(*all_split && flagged != b.chunks
                    || *last_split && b.chunks > 1 && last & 2 == 0),
                "{parser} {name}: {flagged} of {} chunks split, the last {}",
                b.chunks,
                last & 2 != 0
            );
            assert!(
                decode_simd_block_strict(&b.block).as_deref() == Ok(src),
                "{parser} {name}: roundtrip mismatch"
            );
        }
    }
}

/// TestSIMDEncodeSplitBudgetChunk checks that the budget holds per chunk: a chunk that runs stop
/// splitting doesn't stop the next.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_split_budget_chunk() {
    let src = Rng(1).runs(9, 1 << 20);
    let mut out = vec![0; 2 * src.len() + (1 << 16)];
    let mut e = Encoder::new(&mut out);
    e.reset(&src, 0, 0);
    (e.out.limit, e.no_overlap, e.budget) = (isize::MAX / 2, true, true);
    e.split_below = MAX_LEN;
    let mut stopped = false;
    while e.pos + 9 <= src.len() && e.chunks == 0 {
        e.emit_copy_lits(&src[e.pos..e.pos + 1], 1, 8);
        stopped = stopped || !e.no_overlap;
    }
    assert!(
        stopped && e.chunks == 1,
        "stopped {stopped}, {} chunks",
        e.chunks
    );
    e.emit_copy_lits(&src[e.pos..e.pos + 1], 1, 8);
    assert!(!e.overlap, "the next chunk doesn't split");
    // With delta literals, LevelSuperFastSIMD doesn't split: the budget would leave raised
    // references in chunks without the flag.
    let enc = encode_level(&src, LEVEL_SUPER_FAST | LEVEL_DELTA);
    assert!(decode_block(&enc) == Ok(src), "delta: roundtrip mismatch");
}

/// TestSIMDEncodeShortPeriod checks that LevelSmallestSIMD continues long matches with an offset
/// below 32 at a multiple of the offset, in operations of up to 288 bytes instead of 32.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_short_period() {
    struct Ops(usize);
    impl SimdWalker for Ops {
        fn op(&mut self, _: usize, _: usize, _: usize, _: bool) {
            self.0 += 1;
        }
    }
    let mut rng = Rng(1);
    for r in [1, 2, 7, 21, 31] {
        // A short run, a byte that breaks the period, then a long run whose match is a repeat.
        let mut src = rng.random(64);
        while src.len() < 64 + 50 {
            src.push(src[src.len() - r]);
        }
        src.push(!src[src.len() - r]);
        while src.len() < 64 + 50 + 1 + 2000 {
            src.push(src[src.len() - r]);
        }
        src.extend(rng.random(64));
        let enc = encode_level(&src, LEVEL_SMALLEST);
        assert!(decode_block(&enc) == Ok(src), "period {r}");
        let mut ops = Ops(0);
        walk_simd_block(&enc, &mut ops).unwrap();
        assert!(
            ops.0 <= 20,
            "period {r}: {} operations, want at most 20",
            ops.0
        );
    }
}

/// TestSIMDEncodeChunkEdge
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_chunk_edge() {
    for delta in [0, -1, 256] {
        for before in CHUNK_OPS - 3..=CHUNK_OPS {
            let mut rng = Rng(before as u64);
            // Literals, offset and length of each operation.
            let mut ops: Vec<(usize, usize, usize)> =
                (0..before).map(|_| (1, 1 + rng.intn(8), 4)).collect();
            ops.extend([(300, 100, 40), (600, 40, 600), (0, 3, 70), (2, 3, 33)]);
            let mut src = Vec::new();
            for &(lits, off, ml) in &ops {
                for _ in 0..lits {
                    src.push(rng.next() as u8);
                }
                for _ in 0..ml {
                    src.push(src[src.len() - off.min(src.len())]);
                }
            }
            let mut block = vec![0; max_encoded_len(src.len()).unwrap()];
            let mut e = Encoder::new(&mut block[1..]);
            e.reset(&src, delta, 0);
            let mut p = 0;
            for &(lits, off, ml) in &ops {
                let l = &src[p..p + lits];
                p += lits + ml;
                if lits == 0 {
                    e.emit_copy(off, ml);
                } else if off == e.rep {
                    e.emit_repeat_lits(l, ml);
                } else {
                    e.emit_copy_lits(l, off, ml);
                }
            }
            if e.n_tok > 0 {
                e.end_chunk();
            }
            let n = e.finish();
            assert!(n > 0, "block not encoded");
            assert!(
                decode_simd_block_strict(&block[..n + 1]) == Ok(src),
                "delta {delta}, {before} operations before: roundtrip mismatch"
            );
        }
    }
}

/// Returns 1 MiB of literal runs and matches around the lengths where the parsers leave operations
/// to the emitters (Go's `simdTestParseInput`).
fn test_parse_input(rng: &mut Rng) -> Vec<u8> {
    const LENS: [usize; 12] = [0, 1, 4, 8, 31, 32, 33, 287, 288, 289, 290, 600];
    const OFFS: [usize; 10] = [1, 3, 8, 15, 16, 31, 32, 33, 1000, 100000];
    let mut src = vec![0];
    while src.len() < 1 << 20 {
        for _ in 0..LENS[rng.intn(LENS.len())] {
            src.push(rng.next() as u8);
        }
        let off = OFFS[rng.intn(OFFS.len())].min(src.len());
        for _ in 0..LENS[rng.intn(LENS.len())].max(4) {
            src.push(src[src.len() - off]);
        }
    }
    src.truncate(1 << 20);
    src
}

/// TestSIMDEncodeParse checks that the parsers' operations cover the input, which blocks without
/// delta literals don't show, with literal runs and matches around the lengths where the parsers
/// leave operations to the emitters.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_parse() {
    let mut rng = Rng(1);
    let src = test_parse_input(&mut rng);
    let text = rng.text(1 << 20);
    for input in [&src[..64 << 10], &src[..], &text[..]] {
        for l in LEVELS {
            let input = cut(input, l);
            let mut block = vec![0; max_encoded_len(input.len()).unwrap()];
            let mut e = Encoder::new(&mut block[1..]);
            e.parse(input, l);
            assert_eq!(e.pos, input.len(), "size {} level {l}", input.len());
            let n = e.finish();
            assert!(
                n > 0 && decode_simd_block_strict(&block[..n + 1]).as_deref() == Ok(input),
                "size {} level {l}: block of {n} bytes, roundtrip mismatch",
                input.len()
            );
        }
    }
}

/// TestSIMDEncodeDelta
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_delta() {
    let src = Rng(1).text(100000);
    for l in [LEVEL_SMALLEST | LEVEL_DELTA, 2 | LEVEL_DELTA, LEVEL_DELTA] {
        assert_eq!(
            Level::try_from(l),
            Err(crate::Error::InvalidLevel),
            "level {l}"
        );
    }
    for l in LEVELS {
        let enc = encode_level(&src, l);
        let mut modes = [[0; 8]; LITS + 1];
        let mut flags = [0; 2];
        test_stats(&enc, &mut modes, &mut flags);
        let chunks: usize = modes[TOK].iter().sum();
        let want = chunks * (l / LEVEL_DELTA) as usize;
        assert!(
            chunks > 0 && flags[0] == want,
            "level {l}: {} of {chunks} chunks with delta literals, want {want}",
            flags[0]
        );
    }

    // Chunks of literals that are their references plus 0 or 1, then random literals, then
    // again, should take delta, plain and delta literals, in separate literal blocks.
    let mut rng = Rng(1);
    let mut src2: Vec<u8> = Vec::new();
    for delta in [true, false, true] {
        for _ in 0..CHUNK_OPS {
            let p = src2.len();
            for j in 0..6 {
                let mut v = rng.next() as u8;
                if delta && p >= 8 {
                    v = src2[p - 8 + j].wrapping_add(rng.intn(2) as u8);
                }
                src2.push(v);
            }
            let r = 8.min(src2.len());
            for _ in 0..4 {
                src2.push(src2[src2.len() - r]);
            }
        }
    }
    let mut block = vec![0; max_encoded_len(src2.len()).unwrap()];
    let mut e = Encoder::new(&mut block[1..]);
    e.reset(&src2, 256, 0);
    for p in (0..src2.len()).step_by(10) {
        if e.rep == 8 {
            e.emit_repeat_lits(&src2[p..p + 6], 4);
        } else {
            e.emit_copy_lits(&src2[p..p + 6], 8, 4);
        }
    }
    let n = e.finish();
    assert!(n > 0, "block not encoded");
    let switches = e.s.switches.clone();
    let enc = &block[..n + 1];
    assert_eq!(decode_simd_block_strict(enc).as_ref(), Ok(&src2));
    let mut modes = [[0; 8]; LITS + 1];
    let mut flags = [0; 2];
    test_stats(enc, &mut modes, &mut flags);
    let lit_blocks: usize = modes[LITS].iter().sum();
    // Each run of CHUNK_OPS*6 literals needs its own literal blocks.
    let per_run = (CHUNK_OPS * 6).div_ceil(pivco::MAX_BLOCK_SIZE);
    assert!(
        switches[0] == 0 && flags[0] == 2 && lit_blocks == 3 * per_run,
        "switches {switches:?}, {} delta chunks, {lit_blocks} literal blocks; want delta, plain, delta in {} literal blocks",
        flags[0],
        3 * per_run
    );
}

/// TestSIMDEntropyBits checks the bound that put skips new tables with: entropy_bits is at most
/// the entropy, which no table codes below, and the table sizes it adds are those of the tables.
/// It also checks that the values of each stream are below syms and that hist[..syms] holds
/// their counts.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_entropy_bits() {
    let mut rng = Rng(1);
    let mut checks = 0;
    let mut check = |c: &mut Coder, name: &str, layout: usize, v: &[u8]| {
        let k = layout.min(LITS);
        let syms = 2 * CODE_BYTES[k];
        if v.len() <= MIN_CODED {
            return;
        }
        checks += 1;
        c.histogram(v, syms);
        let mut cnt = [0u64; 256];
        for &b in v {
            cnt[b as usize] += 1;
        }
        let n = v.len() as f64;
        let mut h = 0.0;
        for (s, &f) in cnt.iter().enumerate() {
            assert!(
                if s < syms { c.hist[s] == f } else { f == 0 },
                "{name} layout {layout}: value {s}: count {f}, histogram {}",
                c.hist[s]
            );
            if f > 0 {
                h -= f as f64 * (f as f64 / n).log2();
            }
        }
        let low = entropy_bits(&c.hist[..syms], v.len());
        assert!(
            low as f64 <= h,
            "{name} layout {layout}: bound {low} above entropy {h:.3}"
        );
        c.tmp[0].set_code(&c.hist, syms);
        c.tmp[1].set_class(layout, &c.hist, syms);
        for (i, size) in [CODE_BYTES[k], CLASS_BYTES[layout]].into_iter().enumerate() {
            let (cost, ok) = c.tmp[i].cost(&c.hist, syms);
            assert!(
                ok && cost as f64 >= h - 1e-6 && c.tmp[i].n == size,
                "{name} layout {layout} table {i}: cost {cost} (ok {ok}) below entropy {h:.3}, or {} table bytes, want {size}",
                c.tmp[i].n
            );
        }
    };
    let mut s = Scratch::new();
    let lo = [0, 1, 1, 0, 0, 0];
    for layout in 0..=DELTA {
        let syms = 2 * CODE_BYTES[layout.min(LITS)];
        for size in [37, 64, 100, 300, 1000, 4096, 16384, 65535] {
            for _ in 0..20 {
                let mut v = Vec::with_capacity(size);
                match rng.intn(3) {
                    0 => {
                        // Few values, uniform.
                        let r = 1 + rng.intn(8.min(syms - lo[layout]));
                        while v.len() < size {
                            v.push((lo[layout] + rng.intn(r)) as u8);
                        }
                    }
                    1 => {
                        // Skewed.
                        let sc = 0.5 + 8.0 * rng.f64();
                        while v.len() < size {
                            let x = lo[layout] + (rng.exp_f64() * sc) as usize;
                            v.push(x.min(syms - 1) as u8);
                        }
                    }
                    _ => {
                        // Counts just below where log2 truncates most, 2^b + 2^(b-8) - 1.
                        while v.len() < size {
                            let b = 9 + rng.intn(8);
                            let f = ((1 << b) + (1 << (b - 8)) - 1).min(size - v.len());
                            let sym = (lo[layout] + rng.intn(syms - lo[layout])) as u8;
                            v.extend(std::iter::repeat_n(sym, f));
                        }
                    }
                }
                check(&mut s.c, &format!("random size {size}"), layout, &v);
            }
        }
    }
    // The streams of real data.
    let mut inputs = vec![twain(), rng.text(1 << 20), rng.mixed(1 << 20)];
    inputs.extend(bench_files().into_iter().map(|(_, b)| b));
    for (i, input) in inputs.iter().enumerate() {
        for src in input.chunks(64 << 10) {
            for level in 0..3 {
                let mut out = vec![0; max_encoded_len(src.len()).unwrap()];
                let mut e = Encoder::<()>::with_scratch(&mut out, s);
                e.reset(src, 0, 0);
                match level {
                    0 => e.encode_fast_block_64k(src),
                    1 => e.encode_block_64k(src),
                    _ => e.encode_block_better_64k(src),
                }
                let name = format!("input {i} level {level}");
                let (n_tok, n_ll, n_offc, n_esc, n_lits) =
                    (e.n_tok, e.n_ll, e.n_offc, e.n_esc, e.n_lits);
                s = e.s;
                check(&mut s.c, &name, TOK, &s.tok[..n_tok]);
                check(&mut s.c, &name, LL, &s.ll[..n_ll]);
                check(&mut s.c, &name, OFFC, &s.offc[..n_offc]);
                check(&mut s.c, &name, ESC, &s.esc[..n_esc]);
                check(&mut s.c, &name, LITS, &s.buf[..n_lits]);
                check(&mut s.c, &name, DELTA, &s.buf[..n_lits]);
            }
        }
    }
    assert!(checks > 1000, "{checks} histograms");
}

/// TestEncodeHuge at the SIMD levels.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_huge() {
    let data = vec![0u8; crate::MAX_BLOCK_SIZE];
    for l in LEVELS {
        let enc = encode_level(&data, l);
        assert!(is_simd(&enc), "level {l}");
        assert!(enc.len() <= max_encoded_len(data.len()).unwrap());
        assert!(decode_block(&enc) == Ok(data.clone()), "level {l}");
    }
}

/// Go's `FuzzEncodingBlocks` over the seeds `go test -short` runs it on: the two
/// `buildMaxOffsetBoundary` inputs and, with `MINLZ_TESTDATA`, `enc_regressions.zip` and
/// `fuzz/FuzzEncodingBlocks`. Tom Sawyer is added; Go's bench files are left out, as
/// `simd_encode` runs them. Every level encodes from a source against either guard page, as the
/// parsers read ahead and extend matches back, within `max_encoded_len`, the ultra levels inputs
/// of up to 64 KiB, as in Go with `-short`; SIMD blocks decode on every exec tier into a `dst`
/// holding garbage, and with the strict reference decoder. `decoded_len` agrees, as Go's
/// `FuzzDecodeBlock` checks on its seeds, SIMD blocks of the same inputs.
#[test]
#[cfg_attr(miri, ignore)]
fn fuzz_encoding_blocks_seeded() {
    use crate::fuzz_seeds::go_seeds;
    let mut inputs = vec![twain()];
    inputs.extend(go_seeds("enc_regressions.zip"));
    inputs.extend(go_seeds("fuzz/FuzzEncodingBlocks"));
    inputs.extend((1..=2).filter_map(|d| crate::block::tests::build_max_offset_boundary(0, d)));
    let mut dec = Vec::with_capacity(crate::MAX_BLOCK_SIZE);
    for data in inputs.iter().filter(|d| d.len() <= crate::MAX_BLOCK_SIZE) {
        let mut g = crate::guard::Buffer::new(data.len()).unwrap();
        let src = g.slice(data.len(), data.len() & 1 == 0);
        src.copy_from_slice(data);
        for l in [1, 2, 3, 8].into_iter().chain(LEVELS) {
            if (l == 8 || l == LEVEL_ULTRA) && data.len() > 64 << 10 {
                continue;
            }
            let what = format!("{} bytes, level {l}", data.len());
            let enc = encode_level(src, l);
            assert!(enc.len() <= max_encoded_len(data.len()).unwrap(), "{what}");
            assert_eq!(decoded_len(&enc), Ok(data.len()), "{what}");
            if !is_simd(&enc) {
                assert!(decode_block(&enc).as_ref() == Ok(data), "{what}");
                continue;
            }
            super::super::exec::simd_tiers(|t, pv| {
                dec.clear();
                dec.resize(data.len(), 0xfe);
                decode(&mut dec, &enc)
                    .unwrap_or_else(|e| panic!("{what}, {t:?}, pivco {pv:?}: {e}"));
                assert!(dec == *data, "{what}, {t:?}, pivco {pv:?}: mismatch");
            });
            let r = decode_simd_block_strict(&enc);
            assert!(r.as_ref() == Ok(data), "{what}: reference {:?}", r.err());
        }
    }
}

/// TestEncodeRandomStored at the SIMD levels, all of which store random data.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_random_stored() {
    let mut rng = Rng(0);
    for size in [100, 1000, 10000, 100000, 1000000] {
        let src = rng.random(size);
        let want = [&[0, 0], &src[..]].concat();
        for l in LEVELS {
            assert!(encode_level(&src, l) == want, "{size} level {l}");
        }
    }
}

impl Rng {
    /// Returns a random byte that is not in not (Go's `simdOtherByte`).
    fn other(&mut self, not: &[u8]) -> u8 {
        loop {
            let c = self.next() as u8;
            if !not.contains(&c) {
                return c;
            }
        }
    }
}

/// Parses src with the Balanced parser, or with the 64 KB one, as parse does but without the size
/// limit, and returns the repeat offset and the literals (Go's `simdParseRun` with a Balanced
/// parser).
fn better_parse_run(src: &[u8], big: bool) -> (usize, Vec<u8>) {
    let mut out = vec![0; 2 * src.len() + (1 << 16)];
    let mut e = Encoder::new(&mut out);
    e.reset(src, 0, 0);
    e.out.limit = isize::MAX / 2;
    if big {
        e.encode_block_better(src);
    } else {
        e.encode_block_better_64k(src);
    }
    if e.n_tok > 0 {
        e.end_chunk();
    }
    (e.rep, [&e.s.buf[..e.n_lits], e.tail].concat())
}

/// Returns n random bytes with a copy of length bytes at offset off, whose ends Balanced's search
/// checks, so it finds the copy unless a random match comes first. For other lengths only the bytes
/// after the copy differ (Go's `simdShortInput`).
fn short_input(n: usize, off: usize, length: usize) -> Vec<u8> {
    // Not Go's seed n+off: its bytes differ here, and with n+off a short table entry of the copy's
    // source is overwritten before the search reaches the copy.
    let mut rng = Rng((n + off + 1) as u64);
    let mut b = rng.random(n);
    // The positions that the search checks while it finds no match.
    let mut checked = vec![false; n];
    let mut s = 1;
    while s < n {
        checked[s] = true;
        s += 100.min((s >> 7) + 1);
    }
    let mut p = off + 8;
    while !checked[p] || !checked[p - off] {
        p += 1;
    }
    b.copy_within(p - off..p - off + length, p);
    b[p - 1] = rng.other(&[b[p - off - 1]]);
    b[p + length] = rng.other(&[b[p - off + length]]);
    b
}

/// Returns a block where Balanced finds a copy of 4 bytes at offset far+210 that is the repeat
/// offset, which it keeps, where it passes over those at other offsets over its bound, and the
/// position of the copy (Go's `simdFarRepeatInput`). The repeat check finds such copies at the
/// positions that the search checks one after another, so this one is at a position that it
/// reaches with a step of 2.
fn far_repeat_input(rng: &mut Rng, far: usize) -> (Vec<u8>, usize) {
    // Zeros end an operation at q, so the search checks q to q+128, then every other position.
    let mut b = rng.random(16);
    b.resize(16 + 300, 0);
    b[15] = rng.other(&[0]);
    let q = b.len();
    b.extend(rng.random(200));
    (b[q], b[q + 199]) = (rng.other(&[0]), rng.other(&[0]));
    b.resize(b.len() + far, 0);
    b.extend(rng.random(20));
    b[q + 200 + far] = rng.other(&[0]);
    // A copy of 30 bytes at q+10 sets the repeat offset. 140 literals later, the search checks
    // with a step of 2, where 4 bytes at the repeat offset follow, those at q+180.
    let t = b.len();
    b.extend_from_within(q + 10..q + 40);
    b.extend(rng.random(200));
    (b[t - 1], b[t + 30]) = (rng.other(&[b[q + 9]]), rng.other(&[b[q + 40]]));
    let s = t + 30 + 140;
    b.copy_within(q + 180..q + 184, s);
    (b[s - 1], b[s + 4]) = (rng.other(&[b[q + 179]]), rng.other(&[b[q + 184]]));
    (b, s)
}

/// TestSIMDParseAsmBounds without the assembly parsers: the Balanced parsers pass over new
/// matches of 4 and 5 bytes over the offsets of better_max_off, at each bound and one over, and
/// keep them at the repeat offset. Unlike Go's, the bounds are Go's numbers, and the sizes include
/// the first of the next class, so that a wrong bound fails too.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_parse_better_bounds() {
    let classes = [
        (2 << 10, [127, 511]),
        ((2 << 10) + 1, [2047, 16383]),
        (8 << 10, [2047, 16383]),
        ((8 << 10) + 1, [1023, 16383]),
        (64 << 10, [1023, 16383]),
    ];
    for (big, max) in [(true, crate::MAX_BLOCK_SIZE), (false, 64 << 10)] {
        for (n, m) in classes {
            assert_eq!(better_max_off(n), m, "{n} bytes");
            for off in [m[0], m[0] + 1, m[1], m[1] + 1] {
                // The copy of 6 bytes, which is kept, shows that the search finds the shorter
                // ones.
                for length in (4..=6).take_while(|_| off < n / 2) {
                    let (rep, _) = better_parse_run(&short_input(n, off, length), big);
                    let want = length > 5 || off <= m[length & 1];
                    assert!(
                        (rep == off) == want,
                        "big {big}: {n} bytes, copy of {length} at {off}: kept {}",
                        !want
                    );
                }
            }
        }
        // Copies at the repeat offset, over the bound of each size class. Without the copy the
        // block has 4 literals more.
        for far in [0, 2000, 10000, 70000] {
            let (mut src, at) = far_repeat_input(&mut Rng(1), far);
            if src.len() > max {
                continue;
            }
            let (_, g) = better_parse_run(&src, big);
            src[at + 3] = src[at + 3].wrapping_add(1);
            let (_, c) = better_parse_run(&src, big);
            assert!(
                c.len() == g.len() + 4,
                "big {big}: far repeat {far}: {} literals, without the copy {}",
                g.len(),
                c.len()
            );
        }
    }
}

/// TestSIMDEncodeEscapesStored checks that a chunk with more escapes than a pivco block holds
/// stores them. Each operation has long literals and a long match, so two escapes.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_escapes_stored() {
    const LITS_N: usize = MAX_LEN + 8;
    const ML: usize = MAX_LEN + 8;
    const OFF: usize = 2 * MAX_LEN;
    for (ops, stored) in [
        (pivco::MAX_BLOCK_SIZE / 2, 0),
        (pivco::MAX_BLOCK_SIZE / 2 + 1, 1),
    ] {
        let mut rng = Rng(1);
        let mut src = rng.random(OFF);
        for _ in 0..ops {
            src.extend(rng.random(LITS_N));
            for _ in 0..ML {
                src.push(src[src.len() - OFF]);
            }
        }
        let mut block = vec![0; max_encoded_len(src.len()).unwrap()];
        let mut e = Encoder::new(&mut block[1..]);
        e.reset(&src, 0, 0);
        // The first operation also has the literals before its copy.
        e.emit_copy_lits(&src[..OFF + LITS_N], OFF, ML);
        for p in (OFF + LITS_N + ML..src.len()).step_by(LITS_N + ML) {
            e.emit_repeat_lits(&src[p..p + LITS_N], ML);
        }
        // A chunk of CHUNK_OPS operations has already ended.
        if e.n_tok > 0 {
            e.end_chunk();
        }
        let n = e.finish();
        assert!(n > 0, "{ops} operations: block not encoded");
        let enc = &block[..n + 1];
        assert!(
            decode_block(enc).as_ref() == Ok(&src),
            "{ops} operations: roundtrip mismatch"
        );
        let mut modes = [[0; 8]; LITS + 1];
        let mut flags = [0; 2];
        test_stats(enc, &mut modes, &mut flags);
        assert_eq!(
            modes[ESC][STORED], stored,
            "{ops} operations: escape modes {:?}",
            modes[ESC]
        );
    }
}

/// TestSIMDEncodeLiteralsStored checks that LevelSuperFastSIMD only codes literal blocks that
/// save more than 1/16 and LevelFastestSIMD more than 1/32, and that the other levels code any
/// saving. The first quarter of each input is random bytes below the alphabet size, which only
/// literals can code, and the rest repeats 64 bytes, so the block is small enough either way.
#[test]
#[cfg_attr(miri, ignore)]
fn simd_encode_literals_stored() {
    const N: usize = 1 << 20;
    let levels = [
        LEVEL_SUPER_FAST,
        LEVEL_FASTEST,
        LEVEL_BALANCED,
        LEVEL_SMALLEST,
    ];
    for (alphabet, stored) in [
        (256, [true, true, true, true]),
        (240, [true, true, false, false]), // 16 codes of 7 bits and 224 of 8 save 0.8%
        (224, [true, true, false, false]), // 1.8%
        (192, [true, false, false, false]), // 4.2%
        (128, [false, false, false, false]), // 12.5%
        (64, [false, false, false, false]), // 25%
    ] {
        let mut rng = Rng(1);
        let mut src: Vec<u8> = (0..N / 4).map(|_| rng.intn(alphabet) as u8).collect();
        let pat = rng.random(64);
        src.extend(pat.iter().cycle().take(N - N / 4));
        for (l, want) in levels.into_iter().zip(stored) {
            let enc = encode_level(&src, l);
            assert!(
                decode_block(&enc).as_ref() == Ok(&src),
                "alphabet {alphabet}, level {l}: roundtrip mismatch"
            );
            let mut modes = [[0; 8]; LITS + 1];
            let mut flags = [0; 2];
            test_stats(&enc, &mut modes, &mut flags);
            let blocks: usize = modes[LITS].iter().sum();
            let n = modes[LITS][STORED];
            // The last literal block also has literals of the part that repeats, as many as the
            // parser skips, so it can differ from the others.
            assert!(
                blocks >= 4 && (want || n <= 1) && (!want || n + 1 >= blocks),
                "alphabet {alphabet}, level {l}: {n} of {blocks} literal blocks stored, want stored {want}"
            );
        }
    }
}

/// The options of the parses of the ultra tests.
const NO_OPTS: EncodeOptions = EncodeOptions::new();

/// TestUltraSIMDOps: LevelUltraSIMD fits an 8 MiB block of an operation every 3 bytes in the chunks
/// of a block, without the fallback to LevelSmallestSIMD, and never parses a repeat of less than 4
/// bytes without literals: a block has room for operations of 3 bytes on average. Debug builds
/// take Go's `-short` size.
#[test]
#[cfg_attr(miri, ignore)]
fn ultra_simd_ops() {
    let mut rng = Rng(1);
    // Matches of 35 bytes, which run on for 8 bytes into a longer match. The parser can take 32
    // bytes, then the next 3 at the same offset to reach the longer match, but not as a repeat
    // without literals.
    let mut split = Vec::new();
    while split.len() < 512 << 10 {
        let far = rng.random(64);
        let k = 40 + rng.intn(40);
        let pad = rng.random(k);
        split.extend_from_slice(&far);
        split.extend_from_slice(&pad);
        split.extend_from_within(split.len() - 35..);
        split.extend_from_slice(&far[..8]);
        let k = 1 + rng.intn(8);
        let r = rng.random(k);
        split.extend_from_slice(&far);
        split.extend_from_slice(&r);
    }
    for b in split.chunks(64 << 10) {
        for short in [false, true] {
            let mut u = Parser::new();
            parse_simd(&mut u, b, 0, 1, (None, false), None, short, &NO_OPTS);
            let mut rep = 1;
            for q in &u.seqs {
                let (off, ml) = (q.off as usize, q.ml as usize);
                assert!(
                    q.ll > 0 || off != rep || ml >= 4,
                    "short {short}: repeat of {ml} bytes without literals"
                );
                rep = rep_after(off, ml);
            }
        }
    }
    let n = if cfg!(debug_assertions) {
        256 << 10
    } else {
        crate::MAX_BLOCK_SIZE
    };
    // A literal, then 2 bytes at the repeat offset 3.
    let src: Vec<u8> = (0..n)
        .map(|i| match i % 3 {
            0 => rng.next() as u8,
            r => r as u8,
        })
        .collect();
    let mut block = vec![0; max_encoded_len(n).unwrap()];
    let mut e = Encoder::new(&mut block[1..]);
    e.parse(&src, LEVEL_ULTRA);
    let (size, chunks) = (e.finish(), e.chunks);
    let got = decode_simd_block_strict(&block[..size + 1]);
    assert!(
        size > 0 && got.as_ref() == Ok(&src),
        "block of {size} bytes in {chunks} chunks: {:?}",
        got.err()
    );
}

/// TestUltraStreamCounts: the statistics of a LevelUltraSIMD parse count the values that the
/// emitters write to the operation streams, which its prices and its choice of stored streams
/// assume, also with max_length.
#[test]
#[cfg_attr(miri, ignore)]
fn ultra_stream_counts() {
    let src = &test_parse_input(&mut Rng(1))[..64 << 10];
    for max_len in [0, 3] {
        let opts = EncodeOptions::new().max_length(max_len);
        let mut u = Parser::new();
        parse_simd(&mut u, src, 0, 1, (None, false), None, false, &opts);
        let mut first = Stats::new();
        first.init(src);
        let mut block = vec![0; max_encoded_len(src.len()).unwrap()];
        let mut e = Encoder::new(&mut block[1..]);
        e.opts = opts;
        e.reset(src, 0, 0);
        e.emit_ultra(src, &u.seqs);
        assert_eq!(e.chunks, 0, "max_len {max_len}: more than one chunk");
        let s = &e.s;
        let streams: [(&[u8], &[u32], &[u32]); 4] = [
            (&s.tok[..e.n_tok], &u.st.tok, &first.tok),
            (&s.ll[..e.n_ll], &u.st.ll, &first.ll),
            (&s.offc[..e.n_offc], &u.st.off, &first.off),
            (&s.esc[..e.n_esc], &u.st.esc, &first.esc),
        ];
        for (k, (vals, cur, prev)) in streams.into_iter().enumerate() {
            let mut h = [0; 256];
            for &v in vals {
                h[v as usize] += 1;
            }
            for v in 0..cur.len() {
                assert_eq!(
                    cur[v] - prev[v],
                    h[v],
                    "max_len {max_len}, stream {k} value {v}: counted, emitted"
                );
            }
        }
        assert!(
            e.n_esc > 0 && e.n_offc >= 100,
            "max_len {max_len}: few escapes ({}) or offsets ({}) to compare",
            e.n_esc,
            e.n_offc
        );
    }
}

/// TestUltraEmitMinMatch: emit_ultra leaves as literals a match shorter than min_match, which the
/// parse takes whole at the end of its window and a near-align move can make of a later repeat,
/// and a repeat without literals of under 4 bytes, which a move can make of a new offset.
#[test]
fn ultra_emit_min_match() {
    let mut src = Rng(1).random(4096);
    src.copy_within(50..58, 100);
    src.copy_within(158..168, 208);
    let seq = |ll, off, ml| Seq { ll, off, ml };
    for (min_match, seqs) in [
        (2, [seq(100, 50, 5), seq(103, 50, 10)]),
        (0, [seq(100, 50, 5), seq(0, 50, 3)]),
    ] {
        let mut block = vec![0; max_encoded_len(src.len()).unwrap()];
        let mut e = Encoder::new(&mut block[1..]);
        e.opts = EncodeOptions::new().min_match(min_match);
        e.reset(&src, 0, 0);
        e.emit_ultra(&src, &seqs);
        assert_eq!(e.n_tok, 1, "min_match {min_match}: operations");
    }
}

/// A match that no_overlap splits keeps the multiple of its offset as the repeat offset when its
/// last piece ends in a chunk with no more bytes than operations, which can't take an operation of
/// no bytes to set it back.
#[test]
#[cfg_attr(miri, ignore)]
fn ultra_split_ends_chunk() {
    // Each match takes 3 operations: 40 bytes, 160 at offset 80, and none at 40. The 32768th,
    // which ends the first chunk, is a piece of 160 bytes.
    let mut src = Rng(1).random(40);
    for i in 40..40 + 11000 * 200 {
        src.push(src[i - 40]);
    }
    let seqs: Vec<_> = (0..11000)
        .map(|i| Seq {
            ll: if i == 0 { 40 } else { 0 },
            off: 40,
            ml: 200,
        })
        .collect();
    ultra_split_chunks(&src, &seqs);
    // Each match at offset 1 takes 4 operations: 1 byte, 2 at offset 2, 1, and none at 1. Two at
    // offset 100 take one each, so the second piece of the next ends the first chunk, and its last
    // piece is the only operation and byte of the second so far.
    let mut seqs: Vec<_> = (0..8200)
        .map(|i| Seq {
            ll: (i == 0) as u32,
            off: 1,
            ml: 4,
        })
        .collect();
    let far = Seq {
        ll: 0,
        off: 100,
        ml: 4,
    };
    seqs.splice(8191..8191, [far; 2]);
    ultra_split_chunks(&[b'a'; 40000], &seqs);
}

/// Encodes src as seqs with no_overlap(3), in 2 chunks, and checks that it decodes strictly.
fn ultra_split_chunks(src: &[u8], seqs: &[Seq]) {
    let mut block = vec![0; max_encoded_len(src.len()).unwrap()];
    let mut e = Encoder::new(&mut block[1..]);
    e.opts = EncodeOptions::new().no_overlap(3);
    e.reset(src, 0, 0);
    e.emit_ultra(src, seqs);
    e.end_chunk();
    let (size, chunks) = (e.finish(), e.chunks);
    let got = decode_simd_block_strict(&block[..size + 1]);
    assert!(
        chunks == 2 && got.as_deref() == Ok(src),
        "block in {chunks} chunks: {:?}",
        got.err()
    );
}

/// TestUltraMatchToEnd parses blocks that end in a run which also occurs shortly before, so the
/// 3-byte hash and the tree both find a match to the end of the block. Under Miri, it checks the
/// unchecked loads of the 3-byte hash, which simd_encode_short doesn't reach.
#[test]
fn ultra_match_to_end() {
    let mut rng = Rng(1);
    let runs: &[usize] = if cfg!(miri) {
        &[9, 300]
    } else {
        &[9, 16, 100, 300]
    };
    for &run in runs {
        let mut src = rng.random(3000 + 2 * run);
        src[1000..1000 + run].fill(0);
        let n = src.len();
        src[n - run..].fill(0);
        for short in [false, true] {
            let mut u = Parser::new();
            parse_simd(&mut u, &src, 0, 1, (None, false), None, short, &NO_OPTS);
            let covered: usize = u.seqs.iter().map(|q| (q.ll + q.ml) as usize).sum();
            assert!(
                covered <= n,
                "run {run} short {short}: sequences cover {covered} of {n} bytes"
            );
        }
    }
}

/// TestUltraShortRepeats: the short parse doesn't price a match at the repeat offset of less than
/// 4 bytes without literals: the 3-byte hash can find one right after a match.
#[test]
#[cfg_attr(miri, ignore)]
fn ultra_short_repeats() {
    let src = Rng(1).random(4096);
    let mut u = Parser::new();
    parse_simd(&mut u, &src, 0, 1, (None, false), None, true, &NO_OPTS);
    const REP: usize = 100;
    u.opt[0] = Opt {
        rep: REP as u32,
        ..Opt::default()
    };
    for pos in 1..=3 {
        u.opt[pos] = Opt {
            price: MAX_PRICE,
            litlen: pos as u32,
            ..Opt::default()
        };
    }
    u.ms = vec![Match { off: REP, len: 3 }];
    let r0 = u.rep_for(REP, 0);
    u.relax_simd(0, 3, r0);
    assert_eq!(
        u.opt[3].mlen, 0,
        "priced a repeat of {} bytes without literals",
        u.opt[3].mlen
    );
}

/// TestUltraShortMatches: LevelUltraSIMD takes short matches on a block of 16-bit samples, which
/// gain from them, and it decodes.
#[test]
#[cfg_attr(miri, ignore)]
fn ultra_short_matches() {
    let mut rng = Rng(1);
    let mut src = vec![0; (1 << 20) + (64 << 10)];
    let mut v = 30000i32;
    for s in src.chunks_mut(2) {
        v += rng.intn(33) as i32 - 16;
        s.copy_from_slice(&(v as u16).to_le_bytes());
    }
    let (_, short) = sample_short(Scratch::new(), &src, &EncodeOptions::new());
    assert!(short, "the samples did not take short matches");
    let enc = encode_level(&src, LEVEL_ULTRA);
    assert!(decode_block(&enc) == Ok(src), "roundtrip mismatch");
}

/// TestUltraFallbackGate: when blocks of more than 1 MiB try the fallback, and that
/// LevelUltraSIMD still takes it on hex of random bytes, where Smallest's parse is about 7%
/// smaller.
#[test]
#[cfg_attr(miri, ignore)]
fn ultra_fallback_gate() {
    let mut rng = Rng(1);
    let hex: Vec<u8> = (0..2 << 20)
        .map(|_| b"0123456789abcdef"[rng.intn(16)])
        .collect();
    // The order-0 entropy of hex is 4 bits a byte.
    let h0 = hex.len() / 2;
    let mut s = Scratch::new();
    for (src, n, want) in [
        (&hex[..1 << 20], h0 / 4, true),
        (&hex[..(1 << 20) + 1], h0 / 4, false),
        (&hex[..], 0, true),
        (&hex[..], h0, true),
        (&hex[..], h0 * 8 / 10, false),
        (&hex[..], hex.len() / 32 - 1, true),
    ] {
        assert_eq!(
            try_fallback(&mut s.c, src, n),
            want,
            "{} bytes encoded to {n}",
            src.len()
        );
    }
    let (ultra, smallest) = (
        encode_level(&hex, LEVEL_ULTRA),
        encode_level(&hex, LEVEL_SMALLEST),
    );
    // The fallback keeps Ultra's free tables, which can pick other tables than Smallest:
    // practically never larger.
    assert!(
        ultra.len() <= smallest.len() + smallest.len() / 1000,
        "LevelUltraSIMD {} bytes, LevelSmallestSIMD {}",
        ultra.len(),
        smallest.len()
    );
    assert!(decode_block(&ultra) == Ok(hex), "roundtrip mismatch");
}

/// put with dictionary tables (Go's TestDictEncodeSIMDTables at put): the dictionary table that
/// codes a stream best is taken with the mode that selects it and no table bytes, also for delta
/// literals, which take the tables of the literals, and never becomes current, while a table of
/// the block's own does. The current table is tried first, so it keeps a tie.
#[test]
fn put_takes_dict_tables() {
    use super::super::decode_tests::TestDictTab;
    use super::super::decode_tests::dict::{Tabs, test_simd_dict};
    let code = |v: &[u8], syms: usize| {
        let mut h = [0u64; 256];
        v.iter().for_each(|&b| h[b as usize] += 1);
        let mut lens = [0; 256];
        assert!(pivco::build_lengths(&h[..syms], &mut lens));
        TestDictTab {
            mode: CODE_LENS,
            l: lens[..syms].to_vec(),
        }
    };
    let ll: Vec<u8> = (0..2000).map(|i| [1, 1, 1, 2, 2, 3, 5, 9][i % 8]).collect();
    // Literal lengths of 0 have no code, as decoders check.
    let all_ll: Vec<u8> = (1..2 * CODE_BYTES[LL] as u8).collect();
    let lits: Vec<u8> = b"to be or not to be".repeat(100);
    let mut tabs = Tabs::default();
    tabs[LL] = vec![
        code(&all_ll, 2 * CODE_BYTES[LL]),
        code(&ll, 2 * CODE_BYTES[LL]),
    ];
    tabs[LITS] = vec![code(&lits, 256)];
    let d = test_simd_dict(b"content", None, Some(&tabs), None).0;
    let mut s = Scratch::new();
    let mut buf = vec![0; 1 << 16];
    let mut out = Out {
        b: &mut buf,
        n: 0,
        limit: 1 << 16,
    };
    let pc = PutCfg {
        fast_code: 0,
        lit_save: 0,
        table_bits: TABLE_BITS,
        ent: ENTROPY_LIMIT[0],
        shape: false,
        tabs: d.tables(),
        tok4: false,
    };
    // Returns the mode of the record of a put, and the bytes of its table.
    let mut put = |c: &mut Coder, k: usize, v: &[u8], pc: PutCfg| {
        let mut recs = Vec::new();
        c.put::<()>(&mut out, &mut recs, k, v, pc);
        let (e, n) = get_uvarint(&recs).unwrap();
        ((e & 7) as usize, recs.len() - n)
    };
    assert_eq!(put(&mut s.c, LL, &ll, pc), (5, 0));
    assert!(!s.c.have[LL], "a dictionary table became current");
    assert_eq!(put(&mut s.c, LITS, &lits, pc), (5, 0));
    assert_eq!(put(&mut s.c, DELTA, &lits, pc), (5, 0));
    // Without them, the stream takes a table of its own, which becomes current and keeps a tie.
    let (mode, table) = put(&mut s.c, LL, &ll, PutCfg { tabs: None, ..pc });
    assert!(mode == CODE_LENS || mode == CLASS_LENS, "mode {mode}");
    assert!(table > 0 && s.c.have[LL]);
    assert_eq!(put(&mut s.c, LL, &ll, pc), (CURRENT, 0));
}

/// The token tables that put builds for blocks with entries (`SPEC_DICT.md` 2.4): code and class
/// lengths of 200 tokens never give the entry flags 1 and 3 a code, also when the entries have one
/// flag or there are none, and decoders read them as built. The tables that blocks have while
/// they have no entries, of 136 tokens, expand to the tables of 200 tokens that the same tokens
/// get. Go's `TestDictTokenTables`.
#[test]
#[cfg_attr(miri, ignore = "2000 histograms")]
fn token_tables() {
    let mut rng = Rng(8);
    let (mut recs, mut tabs_at) = (Vec::new(), Vec::new());
    for i in 0..2000 {
        let mut h = [0u64; 256];
        match i % 3 {
            // A single token, where codes need a second length.
            0 => h[rng.intn(136)] = 1 + rng.intn(100) as u64,
            1 => {
                for _ in 0..1 + rng.intn(10) {
                    h[rng.intn(136)] += 1 + rng.intn(1000) as u64;
                }
            }
            _ => {
                for v in &mut h[..136] {
                    if rng.intn(3) == 0 {
                        *v = (rng.exp_f64() * 300.0) as u64;
                    }
                }
            }
        }
        // Entries with literals, without, both, or none.
        let flags: &[usize] = [&[0][..], &[2], &[0, 2], &[]][i / 3 % 4];
        for _ in 0..flags.len() * (1 + rng.intn(5)) {
            let f = flags[rng.intn(flags.len())];
            h[(ENT_CODE + rng.intn(16)) << 2 | f] += 1 + rng.intn(200) as u64;
        }
        let ents = !flags.is_empty();
        if h.iter().all(|&c| c == 0) {
            h[0] = 1;
        }
        let mut tabs: [[Table; 2]; 2] = Default::default();
        for (j, syms) in [136, ENT_TOKS].into_iter().enumerate() {
            if ents && syms == 136 {
                continue;
            }
            tabs[j][0].set_code(&h, syms);
            tabs[j][1].set_class(TOK, &h, syms);
            for (k, tab) in tabs[j].iter().enumerate() {
                let name = format!(
                    "histogram {i}, {syms} tokens, {}",
                    ["code lengths", "class lengths"][k]
                );
                let mut lens = [0; 256];
                let n =
                    super::super::table_lens(TOK, tab.mode, &tab.b[..tab.n], syms > 136, &mut lens);
                assert!(
                    n == Some(tab.n) && lens == tab.lens,
                    "{name}: decoded table {n:?}, built {} bytes",
                    tab.n
                );
                pivco::Table::default()
                    .set_lengths(&lens)
                    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
                for (v, &f) in h.iter().enumerate() {
                    assert!(
                        !(f > 0 && lens[v] == 0 || v >= 136 && v & 1 == 1 && lens[v] != 0),
                        "{name}: token {v} (count {f}) has length {}",
                        lens[v]
                    );
                }
            }
            let b = &tabs[j][1].b;
            assert!(
                syms == 136 || b[13] & 15 == 1 && b[14] == 1,
                "histogram {i}: entry flag code {:x} {:x}",
                b[13] >> 4,
                b[14]
            );
        }
        if ents {
            continue;
        }
        // Records around the two tables, as end_chunk writes them, with a junk byte between.
        let [code, class] = &tabs[0];
        recs.clear();
        recs.extend_from_slice(&[1, 2]);
        recs.extend_from_slice(&class.b[..class.n]);
        recs.push(3);
        recs.extend_from_slice(&code.b[..code.n]);
        recs.extend_from_slice(&[4, 5]);
        tabs_at.clear();
        tabs_at.extend([2 << 1 | 1, (3 + class.n) << 1]);
        expand_tok_tabs(&mut recs, &mut tabs_at);
        let [code, class] = &tabs[1];
        let want = [
            &[1, 2][..],
            &class.b[..class.n],
            &[3],
            &code.b[..code.n],
            &[4, 5],
        ]
        .concat();
        assert!(
            recs == want && tabs_at.is_empty(),
            "histogram {i}: expanded {recs:x?}, want {want:x?}"
        );
    }
}

/// Checks that `limited_lens`'s closed forms (n <= 4) and unconstrained Huffman fast path
/// produce bit-identical lengths to package-merge (`limited_lens_pm`), including on ties and
/// tight per-symbol limits.
#[test]
fn limited_lens_matches_package_merge() {
    fn reference_pm(w: &[u64], lim: &[u8]) -> Vec<u8> {
        let mut l = vec![0u8; w.len()];
        let mut sym = [0u8; 24];
        let (mut n, mut max_lim) = (0usize, 0u8);
        for (i, &x) in w.iter().enumerate() {
            if x > 0 {
                sym[n] = i as u8;
                n += 1;
                max_lim = max_lim.max(lim[i]);
            }
        }
        if n < 2 {
            for (li, &wi) in l.iter_mut().zip(w) {
                if wi > 0 || n < 2 {
                    if wi == 0 {
                        n += 1;
                    }
                    *li = 1;
                }
            }
            return l;
        }
        let s = &mut sym[..n];
        for i in 1..n {
            let mut j = i;
            while j > 0 && w[s[j] as usize] < w[s[j - 1] as usize] {
                s.swap(j, j - 1);
                j -= 1;
            }
        }
        limited_lens_pm(n, max_lim, s, w, lim, &mut l);
        l
    }

    fn check(w: &[u64], lim: &[u8]) {
        let mut got = vec![0u8; w.len()];
        limited_lens(w, lim, &mut got);
        let want = reference_pm(w, lim);
        assert_eq!(got, want, "w={w:?} lim={lim:?}");
    }

    // Exhaustive small weight sets for n = 3 (including all ties and permutations) across limits.
    for a in 1..=6u64 {
        for b in 1..=6u64 {
            for c in 1..=6u64 {
                check(&[a, b, c], &[11, 11, 11]);
                check(&[a, b, c], &[2, 2, 2]);
                check(&[a, 0, b, 0, c], &[3, 11, 2, 11, 3]);
            }
        }
    }

    // Exhaustive weight sets for n = 4 (all 6^4 = 1,296 ordered tuples: ties, permutations, etc.).
    for a in 1..=6u64 {
        for b in 1..=6u64 {
            for c in 1..=6u64 {
                for d in 1..=6u64 {
                    check(&[a, b, c, d], &[11, 11, 11, 11]);
                    check(&[a, b, c, d], &[3, 3, 3, 3]);
                    check(&[a, b, c, d], &[2, 2, 2, 2]);
                    check(&[a, b, c, d], &[2, 3, 2, 3]);
                }
            }
        }
    }

    // Exhaustive non-decreasing weight sets for n = 5 (every tie shape + tight limits).
    for a in 1..=5u64 {
        for b in a..=5u64 {
            for c in b..=5u64 {
                for d in c..=5u64 {
                    for e in d..=5u64 {
                        check(&[a, b, c, d, e], &[11; 5]);
                        check(&[a, b, c, d, e], &[3, 3, 3, 4, 4]);
                        check(&[e, d, c, b, a], &[11; 5]);
                    }
                }
            }
        }
    }

    // Randomized sweep over n = 1..=24 with heavy ties, skewed weights, >u32::MAX weights, and
    // real LAYOUTS limits.
    let mut rng = Rng(0x1234_5678);
    let max_cases = if cfg!(miri) { 200 } else { 5_000 };
    let (mut checked_multi, mut checked_large) = (0usize, 0usize);
    for case in 0..max_cases {
        let len = 1 + rng.intn(24);
        let mut w = vec![0u64; len];
        let mut lim = vec![0u8; len];
        let mode = case % 5;
        let tight_lims = case & 1 != 0;
        for i in 0..len {
            if rng.intn(4) == 0 {
                w[i] = 0;
            } else {
                w[i] = match mode {
                    0 => 1 + (rng.intn(5) as u64),             // heavy ties
                    1 => 1u64 << rng.intn(12),                 // powers of 2
                    2 => 1 + (rng.intn(1000) as u64),          // general
                    3 => (1u64 << 31) + (rng.intn(10) as u64), // sum > u32::MAX
                    _ => {
                        // Fibonacci-like deep trees
                        let k = rng.intn(16);
                        [
                            1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987,
                        ][k]
                    }
                };
            }
            lim[i] = if tight_lims {
                (3 + rng.intn(9)) as u8 // 3..=11 (mix of tight binding and infeasible)
            } else {
                (5 + rng.intn(7)) as u8 // 5..=11 (always Kraft-feasible for len <= 24)
            };
        }
        // Feasible length limits l[i] <= lim[i] require Kraft sum sum(2^-lim[i]) <= 1, i.e.,
        // sum(2^(11 - lim[i])) <= 2^11.
        let active = w.iter().filter(|&&x| x > 0).count();
        let cap: u64 = w
            .iter()
            .zip(&lim)
            .filter(|&(&x, _)| x > 0)
            .map(|(_, &li)| 1u64 << (11 - li))
            .sum();
        if active <= 1 || cap <= (1u64 << 11) {
            check(&w, &lim);
            if active >= 2 {
                checked_multi += 1;
                if mode == 3 {
                    checked_large += 1;
                }
            }
        }
        // Also pin non-uniform limits tightly to the unconstrained depths (boundary of the
        // two-queue fast path, with heavy ties).
        if mode == 0 && active >= 3 {
            let unconstrained = reference_pm(&w, &vec![11u8; len]);
            let tight: Vec<u8> = unconstrained
                .iter()
                .map(|&d| {
                    if d == 0 {
                        11
                    } else {
                        (d + rng.intn(2) as u8).min(11)
                    }
                })
                .collect();
            check(&w, &tight);
        }
    }
    assert!(
        checked_multi > max_cases / 2 && checked_large > max_cases / 20,
        "too few randomized cases ran: multi={checked_multi} large={checked_large}"
    );
    // Precomputed Layout::lim matches dynamic MAX_CODE_LEN - max(inlen), and limited_lens matches
    // package-merge on all real SIMD stream layout limits.
    for lay in &LAYOUTS {
        let mut max_in = [0u8; 24];
        for (v, &c) in lay.class.iter().enumerate() {
            if c != 0xff {
                max_in[c as usize] = max_in[c as usize].max(lay.inlen[v]);
            }
        }
        for (&lim, &mi) in lay.lim[..lay.n].iter().zip(&max_in) {
            assert_eq!(lim, pivco::MAX_CODE_LEN as u8 - mi);
        }
        for _ in 0..200 {
            let mut w = vec![0u64; lay.n];
            for wi in &mut w {
                if rng.intn(3) != 0 {
                    *wi = 1 + (rng.intn(20) as u64);
                }
            }
            check(&w, &lay.lim[..lay.n]);
        }
    }
}
