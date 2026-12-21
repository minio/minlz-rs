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

//! Tests of the encoder options: Go's `TestEncodeOpt`, `TestEncodeBackRefBoundary` and
//! `TestSIMDEncodeSplitLongRun`.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::super::STORED;
use super::super::opts::{
    BACK_REFS, ENTROPY_LIMIT, MAX_OPS, MIN_MATCH, MIN_REP_LESS, SPLIT, SPLIT_BELOW, too_short,
};
use super::tests::{LEVELS, Rng, chunk_flags, is_simd, level, twain};
use super::*;
use crate::block::format::get_uvarint;
use crate::block::simd::decode_tests::dict::test_simd_dict;
use crate::reference::{
    DictWalker, RefDict, SimdWalker, decode_simd_block_strict, parse_dict, walk_block_dict,
    walk_simd_block,
};
use crate::stream::simd_test_data;
use crate::{decode, encode, encode_opt};

/// Debug builds test with Go's -short sizes.
const SHORT: bool = cfg!(debug_assertions);

/// Checks that the operations, streams and chunks of a block keep to the options o at level, and
/// counts the operations (the walker of Go's `TestEncodeOpt`).
struct Check<'a> {
    o: &'a EncodeOptions,
    level: i32,
    id: &'a str,
    ops: usize,
}

impl SimdWalker for Check<'_> {
    fn op(&mut self, lits: usize, ml: usize, off: usize, rep: bool) {
        let (o, id) = (self.o, self.id);
        self.ops += 1;
        // No-overlap splits matches of short offsets into shorter operations.
        let splits = o.no_overlap > 0 || self.level == LEVEL_SUPER_FAST;
        // Matches at the repeat offset may be MIN_REP_LESS shorter.
        let mut mm = MIN_MATCH[o.min_match as usize];
        if rep {
            mm = mm.saturating_sub(MIN_REP_LESS);
        }
        assert!(
            splits || ml == 0 || lits == 0 && rep || ml >= mm.min(MAX_LEN),
            "{id}: match of {ml} bytes"
        );
        // Fastest ignores min_match(1).
        let fastest = self.level & !LEVEL_DELTA == LEVEL_FASTEST;
        assert!(
            splits || o.min_match != 1 || fastest || ml == 0 || rep || !too_short(ml, off),
            "{id}: match of {ml} bytes at offset {off}"
        );
        assert!(
            ml == 0 || off >= ml || off >= SPLIT_BELOW[o.no_overlap as usize],
            "{id}: match of {ml} bytes at offset {off}"
        );
        assert!(off <= BACK_REFS[o.back_ref as usize], "{id}: offset {off}");
        for n in [lits, ml] {
            assert!(
                n.wrapping_sub(MAX_LEN + 1) >= SPLIT[o.split_long as usize]
                    && n <= MAX_OPS[o.max_len as usize],
                "{id}: operation of {n} bytes"
            );
        }
    }

    fn entry(&mut self, stream: usize, mode: usize, values: usize, data: usize, table: usize) {
        let (o, l) = (self.o, ENTROPY_LIMIT[self.o.entropy as usize]);
        let size = data + table;
        assert!(
            o.entropy == 0
                || mode == STORED
                || values as isize - size as isize > l.save as isize && 64 * size < values * l.bits,
            "{}: stream {stream} codes {values} values to {size} bytes",
            self.id
        );
    }

    fn chunk(&mut self, flags: u8, _ops: usize) {
        let (o, id) = (self.o, self.id);
        // no_overlap from 2 splits every match below 32 that overlaps, so every chunk has the flag.
        assert!(
            o.no_overlap < 2 || flags & 2 != 0,
            "{id}: chunk without the no-overlap flag"
        );
        assert!(
            !o.no_delta || self.level & LEVEL_DELTA != 0 || flags & 1 == 0,
            "{id}: chunk with delta literals"
        );
    }
}

impl DictWalker for Check<'_> {
    fn simd(&mut self) -> Option<&mut dyn SimdWalker> {
        Some(self)
    }
}

/// Returns the number of operations of SIMD block b, and the most of a chunk.
fn ops_of(b: &[u8]) -> (usize, usize) {
    #[derive(Default)]
    struct W(usize, usize);
    impl SimdWalker for W {
        fn op(&mut self, _: usize, _: usize, _: usize, _: bool) {
            self.0 += 1;
        }
        fn chunk(&mut self, _: u8, ops: usize) {
            self.1 = self.1.max(ops);
        }
    }
    let mut w = W::default();
    walk_simd_block(b, &mut w).unwrap();
    (w.0, w.1)
}

/// The inputs of Go's `TestEncodeOpt`: Tom Sawyer, text, mixed data, simdTestData, and runs of
/// short periods and of lengths around 32 and 64, between random bytes.
fn opt_inputs(rng: &mut Rng) -> Vec<Vec<u8>> {
    // Over 64 KiB, so the back-reference limit of 64 KiB has offsets to cut.
    let size = if SHORT { 96 << 10 } else { 200000 };
    let mut inputs = vec![
        twain(),
        rng.text(size),
        rng.mixed(size),
        simd_test_data(size),
    ];
    let mut runs = Vec::new();
    for p in (1..=40).step_by(3) {
        for n in [p, 33, 64, 65, 100, 300] {
            runs.extend(rng.random(p));
            for _ in 0..n {
                runs.push(runs[runs.len() - p]);
            }
            runs.extend(rng.random(3));
        }
    }
    inputs.push(runs.repeat(3));
    inputs
}

/// Checks the options o, which set n options, with inputs and the dictionaries dicts, as Go's
/// `TestEncodeOpt` does for each of its sets: levels they don't apply to ignore them, and SIMD
/// blocks with them decode and have what they ask for.
fn check_opts(o: EncodeOptions, n: usize, inputs: &[Vec<u8>], dicts: &[(Dict, RefDict)]) {
    let new = EncodeOptions::new();
    let (mut enc, mut plain, mut out) = (Vec::new(), Vec::new(), Vec::new());
    let mut changed = false;
    for (i, src) in inputs.iter().enumerate() {
        // No option reaches the levels without SIMD, so SHORT checks them with sets of several.
        if !SHORT || n > 1 {
            for l in [
                Level::SuperFast,
                Level::Fastest,
                Level::Balanced,
                Level::Smallest,
                Level::Ultra,
            ] {
                let src = if l == Level::Ultra && SHORT {
                    &src[..src.len().min(16 << 10)]
                } else {
                    src
                };
                encode(&mut plain, src, l).unwrap();
                encode_opt(&mut enc, src, l, &o).unwrap();
                assert!(
                    enc == plain,
                    "{o:?} input {i} level {l:?}: options changed the block"
                );
            }
        }
        for &l in &LEVELS {
            let mut src = &src[..];
            if l == LEVEL_ULTRA {
                // Ultra is slow, the more in debug builds.
                src = &src[..src.len().min(if SHORT { 16 << 10 } else { usize::MAX })];
            }
            let id = format!("{o:?} input {i} level {l}");
            let mut w = Check {
                o: &o,
                level: l,
                id: &id,
                ops: 0,
            };
            encode_opt(&mut enc, src, level(l), &o).unwrap();
            // Huffman codes alone compress text.
            assert!(
                !o.lit_only || i != 1 || enc.len() < src.len() * 3 / 4,
                "{id}: {} bytes of {}",
                enc.len(),
                src.len()
            );
            decode(&mut out, &enc).unwrap();
            assert!(out == src, "{id}: decodes wrong");
            if is_simd(&enc) {
                assert_eq!(decode_simd_block_strict(&enc).as_deref(), Ok(src), "{id}");
                walk_simd_block(&enc, &mut w).unwrap();
                assert!(!o.lit_only || w.ops == 0, "{id}: {} operations", w.ops);
                let near = n == 1
                    && o.near_align
                    && i == 1
                    && [LEVEL_BALANCED, LEVEL_SMALLEST, LEVEL_ULTRA].contains(&l);
                // SuperFast and Fastest ignore min_match(1).
                let fast = [LEVEL_SUPER_FAST, LEVEL_FASTEST].contains(&(l & !LEVEL_DELTA));
                // Not Ultra with min_match(1): on Go's own text of 96 KiB it takes 5488 operations,
                // 5473 without, and on this text cut to 16 KiB 1158, 1154 without, as Go does.
                let fewer = n == 1
                    && (o.op_cost > 0 || o.min_match > 0)
                    && i == 1
                    && !(l == LEVEL_ULTRA && o.min_match == 1)
                    && (l == LEVEL_SMALLEST
                        || l == LEVEL_ULTRA
                        || o.min_match > 1
                        || o.min_match == 1 && !fast);
                if (o.shape || o.back_ref > 0) && !changed || near || fewer {
                    encode(&mut plain, src, level(l)).unwrap();
                    changed = changed || plain != enc;
                }
                // On text, near matches move at the levels that move them, for little size.
                // Sets of more options only check the limits.
                if near {
                    assert!(
                        plain != enc && enc.len() <= plain.len() + plain.len() / 50,
                        "{id}: {} bytes, {} without the option",
                        enc.len(),
                        plain.len()
                    );
                }
                // On text, Smallest and Ultra must take fewer operations for their cost.
                if fewer {
                    assert!(
                        w.ops < ops_of(&plain).0,
                        "{id}: no fewer operations than without the option"
                    );
                }
            }
            if SHORT && l == LEVEL_ULTRA {
                continue;
            }
            for (j, (d, r)) in dicts.iter().enumerate() {
                d.encode(&mut enc, src, level(l), Some(&o)).unwrap();
                d.decode(&mut out, &enc).unwrap();
                assert!(out == src, "{id} with dictionary {j}: decodes wrong");
                w.ops = 0;
                walk_block_dict(&enc, Some(r), &mut w).unwrap();
                assert!(!o.lit_only || w.ops == 0, "{id} with dictionary {j}");
            }
        }
    }
    assert!(
        !o.shape && o.back_ref == 0 || changed,
        "{o:?} changed no block"
    );
    if o.big_chunks || o.small_chunks {
        // Text of 1 MiB has more operations than a chunk of 32768 holds at every level. Without
        // the options the largest chunk is full.
        let src = Rng(2).text(1 << 20);
        let mut want = [
            (CHUNK_LIMIT, CHUNK_OPS, CHUNK_OPS),
            (SMALL_CHUNK_LIMIT, SMALL_CHUNK_OPS, SMALL_CHUNK_OPS),
        ];
        if o.big_chunks {
            want[1] = (BIG_CHUNK_LIMIT, CHUNK_OPS + 1, 2 * CHUNK_OPS - 1);
        }
        for &l in &LEVELS {
            if SHORT && l & !LEVEL_DELTA > LEVEL_BALANCED {
                continue;
            }
            for (k, with) in [new, o].iter().enumerate() {
                encode_opt(&mut enc, &src, level(l), with).unwrap();
                let (_, h) = get_uvarint(&enc[1..]).unwrap();
                let (limit, most) = (enc[1 + h] & 7, ops_of(&enc).1);
                let (wl, lo, hi) = want[k];
                assert!(
                    limit == wl && (lo..=hi).contains(&most),
                    "{o:?} level {l}, options {}: chunk limit {limit}, chunks of up to {most} \
                     operations",
                    k == 1
                );
                decode(&mut out, &enc).unwrap();
                assert!(out == src, "{o:?} level {l}, options {}", k == 1);
            }
        }
    }
    if o.no_delta {
        // Records that change a little take delta literals at Smallest and Ultra, unless the
        // option says no.
        let mut rng = Rng(3);
        let (mut rec, mut recs) = (rng.random(64), Vec::new());
        while recs.len() < if SHORT { 64 << 10 } else { 256 << 10 } {
            for _ in 0..4 {
                let j = rng.intn(rec.len());
                rec[j] = rec[j].wrapping_add(rng.intn(5) as u8).wrapping_sub(2);
            }
            recs.extend_from_slice(&rec);
        }
        for l in [LEVEL_SMALLEST, LEVEL_ULTRA] {
            for on in [true, false] {
                encode_opt(&mut enc, &recs, level(l), &new.delta(on)).unwrap();
                let mut delta = 0;
                chunk_flags(&enc, |f| delta += usize::from(f & 1));
                assert_eq!(delta > 0, on, "level {l}, delta {on}: {delta} delta chunks");
            }
        }
    }
}

/// Go's `TestEncodeOpt`: SIMD blocks with each set of options, with and without dictionaries,
/// decode and keep to them, and the levels without SIMD ignore them. The sets run in parallel.
#[test]
#[cfg_attr(miri, ignore = "MiB of encodes")]
fn encode_opt_sets() {
    let o = EncodeOptions::new();
    let sets = [
        (o.no_overlap(1), 1),
        (o.no_overlap(2), 1),
        (o.no_overlap(3), 1),
        (o.split_long(1), 1),
        (o.split_long(2), 1),
        (o.max_length(1), 1),
        (o.max_length(3), 1),
        (o.split_long(1).max_length(3), 2),
        (o.entropy_limit(1), 1),
        (o.entropy_limit(3), 1),
        (o.entropy_limit(6), 1),
        (o.op_cost(4), 1),
        (o.near_align(true), 1),
        (o.shape_tables(true), 1),
        (o.limit_back_ref(3), 1),
        (o.min_match(1), 1),
        (o.min_match(4), 1),
        (o.delta(false), 1),
        (o.big_chunks(true), 1),
        (o.small_chunks(true), 1),
        (o.literals_only(true), 1),
        (o.no_overlap(2).split_long(2).entropy_limit(2), 3),
        (o.no_overlap(3).split_long(1).max_length(3), 3),
        (o.near_align(true).limit_back_ref(3).min_match(3), 3),
        (o.near_align(true).min_match(1), 2),
    ];
    let inputs = opt_inputs(&mut Rng(1));
    // A dictionary without and one with a phrase book, of pieces of the text input, for the
    // parsers that take entries.
    let content = &inputs[0][..8 << 10];
    let entries: Vec<Vec<u8>> = (0..64)
        .map(|j| inputs[1][10000 + 997 * j..][..16].to_vec())
        .collect();
    let dicts: Vec<(Dict, RefDict)> = [
        Dict::from_content(content, Some(1)).unwrap(),
        test_simd_dict(content, None, None, Some(&entries)).0,
    ]
    .into_iter()
    .map(|d| {
        let r = parse_dict(d.as_bytes()).unwrap();
        (d, r)
    })
    .collect();
    let next = AtomicUsize::new(0);
    let run = || {
        while let Some(&(o, n)) = sets.get(next.fetch_add(1, Ordering::Relaxed)) {
            check_opts(o, n, &inputs, &dicts);
        }
    };
    // wasm32-wasip1 has no threads, nor their parallelism.
    match std::thread::available_parallelism().map_or(1, |n| n.get().min(8)) {
        1 => run(),
        threads => std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(run);
            }
        }),
    }
}

/// Options that reach the parsers' and emitters' exits, at every SIMD level, also with a phrase
/// book, on a few KiB, which Miri runs: the parsers' loads are unchecked.
#[test]
fn encode_opt_small() {
    let o = EncodeOptions::new();
    let sets = [
        o.min_match(3).limit_back_ref(3),
        o.min_match(1).near_align(true).split_long(2),
        o.no_overlap(3).max_length(3).small_chunks(true),
        o.big_chunks(true).entropy_limit(2).shape_tables(true),
        o.literals_only(true),
    ];
    let mut rng = Rng(7);
    let mut src = rng.text(if cfg!(miri) { 2500 } else { 20000 });
    let runs: Vec<u8> = (0..src.len()).map(|i| (i / 7 % 5) as u8).collect();
    src.extend(runs);
    let entries: Vec<Vec<u8>> = (0..16).map(|j| src[100 * j..][..12].to_vec()).collect();
    let d = test_simd_dict(&src[..1000], None, None, Some(&entries)).0;
    let (mut enc, mut out) = (Vec::new(), Vec::new());
    for o in sets {
        for &l in &LEVELS {
            if l == LEVEL_ULTRA && cfg!(miri) {
                continue;
            }
            encode_opt(&mut enc, &src, level(l), &o).unwrap();
            decode(&mut out, &enc).unwrap();
            assert!(out == src, "{o:?} level {l}");
            d.encode(&mut enc, &src, level(l), Some(&o)).unwrap();
            d.decode(&mut out, &enc).unwrap();
            assert!(out == src, "{o:?} level {l} with a dictionary");
        }
    }
}

/// The parsers' instances with the checks of the options (parse_opts) encode as those without
/// where the options change nothing: limit_back_ref(1) allows every offset of these inputs. With
/// both dictionaries of encode_opt_sets, for the parsers of dictionaries and phrase books.
#[test]
#[cfg_attr(miri, ignore = "MiB of encodes")]
fn encode_opt_checks_agree() {
    let inputs = opt_inputs(&mut Rng(3));
    let content = &inputs[0][..8 << 10];
    let entries: Vec<Vec<u8>> = (0..64)
        .map(|j| inputs[1][10000 + 997 * j..][..16].to_vec())
        .collect();
    let dicts = [
        Dict::from_content(content, Some(1)).unwrap(),
        test_simd_dict(content, None, None, Some(&entries)).0,
    ];
    let o = EncodeOptions::new().limit_back_ref(1);
    let (mut plain, mut enc) = (Vec::new(), Vec::new());
    for (i, src) in inputs.iter().enumerate() {
        assert!(
            content.len() + src.len() < 1 << 20,
            "input {i} reaches the limit"
        );
        for &l in LEVELS.iter().filter(|&&l| l != LEVEL_ULTRA) {
            encode(&mut plain, src, level(l)).unwrap();
            encode_opt(&mut enc, src, level(l), &o).unwrap();
            assert!(enc == plain, "input {i} level {l}");
            for (j, d) in dicts.iter().enumerate() {
                d.encode(&mut plain, src, level(l), None).unwrap();
                d.encode(&mut enc, src, level(l), Some(&o)).unwrap();
                assert!(enc == plain, "input {i} level {l} dictionary {j}");
            }
        }
    }
}

/// limit_back_ref allows a match at the limit, and none one byte past it. SuperFast and Fastest
/// search few positions of such data, so they may miss the match. Go's
/// `TestEncodeBackRefBoundary`.
#[test]
#[cfg_attr(miri, ignore = "blocks of 64 KiB")]
fn encode_back_ref_boundary() {
    struct W {
        off: usize,
        found: usize,
        max_off: usize,
    }
    impl SimdWalker for W {
        fn op(&mut self, _: usize, ml: usize, off: usize, _: bool) {
            if ml > 0 {
                self.max_off = self.max_off.max(off);
                if off == self.off {
                    self.found += ml;
                }
            }
        }
    }
    const STEP: u8 = 3;
    let mut rng = Rng(1);
    let limit = BACK_REFS[STEP as usize];
    let phrase = rng.random(200);
    let opts = EncodeOptions::new().limit_back_ref(STEP);
    let (mut b, mut out) = (Vec::new(), Vec::new());
    for &l in &LEVELS {
        for (off, want) in [(limit, true), (limit + 1, false)] {
            // 16 values between the copies of the phrase, so the block compresses without them.
            // The bytes after the copies are equal too.
            let mut src = phrase.clone();
            while src.len() < off {
                src.push(b'a' + rng.intn(16) as u8);
            }
            src.extend_from_slice(&phrase);
            src.extend_from_within(phrase.len()..phrase.len() + 100);
            encode_opt(&mut b, &src, level(l), &opts).unwrap();
            let mut w = W {
                off,
                found: 0,
                max_off: 0,
            };
            assert_eq!(walk_simd_block(&b, &mut w).as_deref(), Ok(&src[..]));
            decode(&mut out, &b).unwrap();
            assert!(out == src, "level {l} offset {off}: decodes wrong");
            assert!(
                w.max_off <= limit,
                "level {l}: offset {} past {limit}",
                w.max_off
            );
            let searches = l & !LEVEL_DELTA >= LEVEL_BALANCED;
            let got = w.found >= phrase.len() / 2;
            assert!(
                got == want || !got && !searches,
                "level {l}: {} bytes matched at offset {off}, want a match: {want}",
                w.found
            );
        }
    }
}

/// A long run at a short offset takes no more operations with no_overlap(1) than with 2: past
/// 16, its rest goes on to an offset from 32, as with 2. Go's `TestSIMDEncodeSplitLongRun`.
#[test]
fn simd_encode_split_long_run() {
    let src = vec![b'a'; 1001];
    let ops = |n: u8| {
        let mut out = vec![0; 2 * src.len() + (1 << 16)];
        let mut e = Encoder::new(&mut out[1..]);
        e.opts = EncodeOptions::new().no_overlap(n);
        e.reset(&src, 0, 0);
        e.out.limit = isize::MAX / 2;
        e.emit_copy_lits(&src[..1], 1, src.len() - 1);
        let ops = e.n_tok;
        e.end_chunk();
        let size = e.finish();
        assert_eq!(
            decode_simd_block_strict(&out[..1 + size]).as_deref(),
            Ok(&src[..]),
            "no_overlap({n})"
        );
        ops
    };
    let (one, two) = (ops(1), ops(2));
    assert!(
        one <= two,
        "{one} operations with no_overlap(1), {two} with 2"
    );
}
