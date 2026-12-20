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

//! Ports of the type 4 parts of Go's `TestDictEncodeSIMD*` (`dict_test.go`). Every block decodes
//! on every tier and with the reference decoder; `tests/dict_fixtures.rs` compares the blocks with
//! Go's. Go's tests also compare its Go and assembly parsers, which Rust doesn't have.

use super::tests::{
    SIMD_LEVELS, SLOW, encode, noise, record_entries, records, ref_dict, simd_modes,
};
use super::*;
use crate::block::max_encoded_len;
use crate::block::simd::decode_tests::dict::{each_tier, full_tables, test_simd_dict};
use crate::block::simd::{CLASS_LENS, CODE_LENS, TOK};
use crate::dict::{SIMD_DICT_BLOCK_TYPE, SIMD_PHRASE_BLOCK_TYPE};
use crate::reference::{DictWalker, RefDict, walk_block_dict};

/// The operations of a chunk (`SPEC_SIMD.md` 4.1, chunk limit 5).
const CHUNK_OPS: usize = 1024 << 5;

/// Counts the operations of a block that copy bytes: entries and matches, and the number of
/// those before the first entry.
#[derive(Default)]
struct Ops {
    ops: usize,
    ents: usize,
    first: Option<usize>,
}

impl DictWalker for Ops {
    fn copy(&mut self, _: usize, _: usize, _: usize, _: bool) {
        self.ops += 1;
    }

    fn entry(&mut self, _: usize, _: usize) {
        self.first.get_or_insert(self.ops);
        (self.ops, self.ents) = (self.ops + 1, self.ents + 1);
    }
}

/// Checks that block, which d encoded from src at level, is no larger than a stored block, is
/// stored or of type 2, or of type 4 with a phrase book, decodes to src on every tier and with
/// the reference decoder, and is of type 4 exactly when it has entries. Returns its operations.
/// Go's `testPhraseCheck` at the SIMD levels.
fn check4(d: &Dict, rd: &RefDict, src: &[u8], block: &[u8], name: &str) -> Ops {
    assert!(
        block.len() <= max_encoded_len(src.len()).unwrap(),
        "{name}: {} bytes encoded to {}",
        src.len(),
        block.len()
    );
    let typ = match d.block_header(block) {
        Ok(None) => 0,
        Ok(Some(b)) => b.typ,
        Err(e) => panic!("{name}: {e}"),
    };
    assert!(
        typ == 0
            || typ == SIMD_DICT_BLOCK_TYPE
            || typ == SIMD_PHRASE_BLOCK_TYPE && d.phrases().is_some(),
        "{name}: block type {typ}"
    );
    each_tier(|tier| {
        let mut out = Vec::new();
        match d.decode(&mut out, block) {
            Ok(()) => assert!(
                out == src,
                "{name}, {tier}: the block decodes to other bytes"
            ),
            Err(e) => panic!("{name}, {tier}: {e}"),
        }
    });
    let mut ops = Ops::default();
    match walk_block_dict(block, Some(rd), &mut ops) {
        Ok(out) => assert!(out == src, "{name}: the reference decodes other bytes"),
        Err(e) => panic!("{name}: reference: {e}"),
    }
    assert_eq!(
        ops.ents > 0,
        typ == SIMD_PHRASE_BLOCK_TYPE,
        "{name}: block of type {typ} with {} entries",
        ops.ents
    );
    ops
}

/// n bytes of a few letters, which hold none of the entries of [`record_entries`]. Go's
/// `testDictContent`, with another generator.
fn letters(seed: u64, n: usize) -> Vec<u8> {
    const ALPHABET: &[u8] = b"aaabbcdef\x00\xff";
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ALPHABET[(x % ALPHABET.len() as u64) as usize]
        })
        .collect()
}

/// TestDictEncodeSIMDPhrases: blocks at the SIMD levels with phrase books, in dictionaries of
/// content of 0, 20 KiB, 64 KiB and 128 KiB, with and without a repeat position and dictionary
/// tables, decode as check4 checks. A block without entries is of type 2 (`SPEC_DICT.md`
/// Appendix B), and a phrase book whose entries the blocks don't hold changes no block: the levels
/// take entries with the tables they have without them. The sizes reach setup B, the classes of
/// up to 64 KiB of content and block (with content of 20 KiB, from 32 KiB without), and those of
/// larger blocks.
#[test]
#[cfg_attr(miri, ignore = "large blocks")]
fn simd_phrases() {
    let recs = records(2, if SLOW { 1 << 20 } else { MAX_BLOCK_SIZE });
    let content = records(1, MAX_DICT_CONTENT_SIZE);
    let entries = record_entries();
    // Entries that the records don't hold.
    let foreign: Vec<Vec<u8>> = entries
        .iter()
        .map(|e| [&e.to_ascii_uppercase()[..], b"\x01"].concat())
        .collect();
    let mut sizes = vec![100, 4 << 10, 32 << 10, 64 << 10];
    if !SLOW {
        sizes.push(1 << 20);
    }
    let tabs = full_tables();
    let mut t4 = [0; SIMD_LEVELS.len()];
    for cl in [0, 20 << 10, 64 << 10, MAX_DICT_CONTENT_SIZE] {
        for rep in [None, Some(cl / 2)] {
            if rep.is_some_and(|r| r >= cl) {
                continue;
            }
            for tabs in [None, Some(&tabs)] {
                let c = &content[..cl];
                let d = test_simd_dict(c, rep, tabs, Some(&entries)).0;
                let other = test_simd_dict(c, rep, tabs, Some(&foreign)).0;
                let plain = test_simd_dict(c, rep, tabs, None).0;
                let rd = ref_dict(&d);
                let mut sizes = sizes.clone();
                if cl == MAX_DICT_CONTENT_SIZE && rep.is_some() && tabs.is_some() && !SLOW {
                    // The largest block, of many chunks.
                    sizes.push(MAX_BLOCK_SIZE - cl);
                }
                for (l, level) in SIMD_LEVELS.into_iter().enumerate() {
                    for &n in &sizes {
                        if level == Level::UltraSimd && n > 64 << 10 {
                            continue;
                        }
                        let name = format!(
                            "content {cl}, repeat {rep:?}, tables {}, {level:?}, {n} bytes",
                            tabs.is_some()
                        );
                        let src = &recs[..n];
                        let b = encode(&d, src, level);
                        let ops = check4(&d, &rd, src, &b, &name);
                        t4[l] += usize::from(ops.ents > 0);
                        if matches!(level, Level::SmallestSimd | Level::UltraSimd) && n == 64 << 10
                        {
                            assert!(ops.ents > 0, "{name}: no entries");
                        }
                        assert!(
                            encode(&other, src, level) == encode(&plain, src, level),
                            "{name}: a phrase book of no use changes the block"
                        );
                    }
                }
            }
        }
    }
    for (level, n) in SIMD_LEVELS.iter().zip(t4) {
        assert!(n > 0, "{level:?} wrote no blocks with entries");
    }
}

/// TestDictEncodeSetupB at the SIMD levels with setup B: blocks of contents of up to 128 KiB, with
/// and without a repeat position and a phrase book, in blocks of up to 64 KiB, of new records and
/// from the repeat position on, decode as check4 checks, and encode the same again after a block
/// of another size, with tables from the pools.
#[test]
#[cfg_attr(miri, ignore = "large blocks")]
fn simd_setup_b() {
    let _g = force_setup(Some(Setup::B));
    let recs = records(2, 64 << 10);
    let sizes = [
        1,
        16,
        17,
        18,
        19,
        20,
        32,
        33,
        100,
        1 << 10,
        (1 << 10) + 1,
        4 << 10,
        (4 << 10) + 1,
        16 << 10,
        (16 << 10) + 1,
        64 << 10,
    ];
    let mut types = [0; 5];
    for cl in [0, 1, 300, 4 << 10, 64 << 10, MAX_DICT_CONTENT_SIZE] {
        let content = records(1, cl);
        for rep in [None, Some(cl / 2)]
            .into_iter()
            .filter(|r| r.is_none_or(|r| r < cl))
        {
            for d in [
                test_simd_dict(&content, rep, None, None).0,
                test_simd_dict(&content, rep, None, Some(&record_entries())).0,
            ] {
                let rd = ref_dict(&d);
                for n in sizes {
                    let r = d.repeat().min(cl);
                    let at = [&content[cl - r..], &recs[..n]].concat()[..n].to_vec();
                    for src in [&recs[..n], &at[..]] {
                        for level in [Level::FastestSimd, Level::BalancedSimd] {
                            let name = format!(
                                "content {cl}, repeat {rep:?}, book {}, {n} bytes, {level:?}",
                                d.phrases().is_some()
                            );
                            let b = encode(&d, src, level);
                            check4(&d, &rd, src, &b, &name);
                            if let Some(h) = d.block_header(&b).unwrap() {
                                types[h.typ as usize] += 1;
                            }
                            encode(&d, &recs[n / 3..], level);
                            assert!(encode(&d, src, level) == b, "{name}: the block changed");
                        }
                    }
                }
            }
        }
    }
    assert!(types[2] > 0 && types[4] > 0, "block types {types:?}");
}

/// TestDictEncodeSIMDPhrases: a block whose first chunk of operations holds no entries, and the
/// second does. Its token tables before the first entry get the form of type 4.
#[test]
#[cfg_attr(miri, ignore = "large blocks")]
fn simd_phrases_second_chunk() {
    let src = [letters(9, 512 << 10), records(2, 64 << 10)].concat();
    let content = records(1, 1000);
    let d = test_simd_dict(&content, None, None, Some(&record_entries())).0;
    let rd = ref_dict(&d);
    let mut levels = vec![Level::SmallestSimd];
    if !SLOW {
        levels.push(Level::UltraSimd);
    }
    for level in levels {
        let b = encode(&d, &src, level);
        let name = format!("{level:?}");
        let ops = check4(&d, &rd, &src, &b, &name);
        assert!(
            ops.first.is_some_and(|f| f >= CHUNK_OPS),
            "{name}: first entry after {:?} operations",
            ops.first
        );
        let mut modes = [[0; 8]; 6];
        simd_modes(&rd, &b, &mut modes);
        assert!(
            modes[TOK][CODE_LENS] + modes[TOK][CLASS_LENS] >= 2,
            "{name}: token tables {:?}",
            modes[TOK]
        );
    }
}

/// TestDictEncodeSIMDPhrasesLongLits: the parsers price an entry after more than 29+65536
/// literals, whose header takes 4 bytes (entry_cost): an entry of 6 bytes then gains nothing.
/// Every position of a run of a period starts an entry. The entries of the first period are
/// apart, over random bytes. The run of the second follows them, where neither a match nor the
/// repeat offset is.
#[test]
#[cfg_attr(miri, ignore = "large blocks")]
fn simd_phrases_long_lits() {
    let periods = [b"QZXJVK", b"WMPRTY"];
    let entries: Vec<Vec<u8>> = periods
        .iter()
        .flat_map(|p| (0..p.len()).map(|i| [&p[i..], &p[..i]].concat()))
        .collect();
    let d = test_simd_dict(&[], None, None, Some(&entries)).0;
    let rd = ref_dict(&d);
    let random = noise(1, 4000 + (1 << 17));
    for lits in [29 + (1 << 16) - 100, 29 + (1 << 16) + 1000] {
        let mut src = Vec::new();
        for pair in random[..4000].chunks(2) {
            src.extend_from_slice(periods[0]);
            src.extend_from_slice(pair);
        }
        src.extend_from_slice(&random[4000..4000 + lits]);
        src.extend_from_slice(&periods[1].repeat(500));
        for level in [Level::FastestSimd, Level::BalancedSimd] {
            let name = format!("{lits} literals, {level:?}");
            let b = encode(&d, &src, level);
            check4(&d, &rd, &src, &b, &name);
        }
    }
}

/// Random contents, phrase books, blocks, repeat positions and setups, as `encode_phrases_cases`
/// has them for Go's `FuzzDictEncodePhrases`: every SIMD level encodes blocks that decode as check4
/// checks. The entries are the book cut at its zero bytes.
#[test]
#[cfg_attr(miri, ignore = "the tables of Smallest and Ultra")]
fn simd_phrases_cases() {
    let mut x = 10u64;
    let mut rng = move |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    };
    let setups = [
        None,
        Some(Setup::C),
        Some(Setup::A),
        Some(Setup::F),
        Some(Setup::B),
    ];
    for i in 0..if SLOW { 20 } else { 100 } {
        let recs = records(i + 20, 24 << 10);
        let (cl, n) = (rng(4 << 10), rng(20 << 10));
        let content = &recs[..cl];
        let mut src = recs[cl..cl + n].to_vec();
        let book: Vec<u8> = match rng(3) {
            0 => record_entries()[..rng(600) + 1].join(&0),
            1 => letters(i, rng(3000)),
            _ => (0..rng(3000)).map(|_| b"ab\0"[rng(3)]).collect(),
        };
        if rng(4) == 0 {
            let step = rng(16) + 1;
            for b in src.iter_mut().step_by(step) {
                *b = rng(256) as u8;
            }
        }
        let entries: Vec<Vec<u8>> = book
            .split(|&b| b == 0)
            .take(65535)
            .map(|e| e[..e.len().min(64)].to_vec())
            .collect();
        let rep = (cl > 0 && rng(2) == 0).then(|| rng(cl));
        let setup = setups[rng(5)];
        let d = test_simd_dict(content, rep, None, Some(&entries)).0;
        let rd = ref_dict(&d);
        let _g = force_setup(setup);
        for level in SIMD_LEVELS {
            let name = format!(
                "case {i}: content {cl}, {} entries, {n} bytes, repeat {rep:?}, setup {setup:?}, \
                 {level:?}",
                entries.len()
            );
            check4(&d, &rd, &src, &encode(&d, &src, level), &name);
        }
    }
}

/// TestDictEncodePhrasesConcurrent at the SIMD levels: threads that share a dictionary with a
/// phrase book encode as one does, also while they build its indexes.
#[test]
#[cfg_attr(miri, ignore = "threads")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn simd_phrases_concurrent() {
    let content = records(1, 32 << 10);
    let recs = records(2, 64 << 10);
    let srcs = [&recs[..100], &recs[100..5000], &recs[5000..]];
    let dict = || test_simd_dict(&content, Some(1000), None, Some(&record_entries())).0;
    let d = dict();
    let cases: Vec<(Level, &[u8])> = SIMD_LEVELS
        .iter()
        .flat_map(|&l| srcs.iter().map(move |&s| (l, s)))
        .collect();
    let want: Vec<Vec<u8>> = cases.iter().map(|&(l, s)| encode(&d, s, l)).collect();
    let d = dict();
    std::thread::scope(|sc| {
        for g in 0..4 {
            let (d, cases, want) = (&d, &cases, &want);
            sc.spawn(move || {
                for j in 0..want.len() {
                    let i = (j + g * 5) % want.len();
                    let (l, s) = cases[i];
                    assert!(encode(d, s, l) == want[i], "{l:?}, block {i}");
                }
            });
        }
    });
}

/// Stream chunks of dictionaries with a phrase book at the SIMD levels: blocks of type 2 or 4
/// after the content in front of them, as Dict::encode writes them, or 0 when no smaller than the
/// block.
#[test]
#[cfg_attr(miri, ignore = "the tables of Smallest and Ultra")]
fn simd_phrase_chunks() {
    let content = records(1, 32 << 10);
    let d = test_simd_dict(&content, Some(1000), None, Some(&record_entries())).0;
    let mut types = [0; 5];
    for level in SIMD_LEVELS {
        // Records take entries, the letters none.
        for src in [
            records(2, 65),
            records(2, 20 << 10),
            letters(5, 4000),
            noise(3, 4000),
        ] {
            let buf = [&content[..], &src].concat();
            let mut dst = vec![7; 3];
            let n = encode_simd_chunk(&d, &mut dst, 3, &buf, level, &EncodeOptions::new()).unwrap();
            let b = encode(&d, &src, level);
            let name = format!("{level:?}, {} bytes", src.len());
            assert_eq!(dst[..3], [7; 3], "{name}");
            match d.block_header(&b).unwrap() {
                Some(h) => {
                    types[h.typ as usize] += 1;
                    assert!(n > 0 && dst[3..3 + n] == b[1..], "{name}: differs");
                }
                None => assert_eq!(n, 0, "{name}: not stored"),
            }
        }
    }
    assert!(types[2] > 0 && types[4] > 0, "block types {types:?}");
}

/// The parsers of SuperFast, Fastest and Balanced that take entries, with setup A without content
/// and with setup B and A after content, on blocks small enough for Miri, which checks their
/// unchecked loads.
#[test]
fn simd_phrases_small() {
    let recs = records(2, 6000);
    let content = records(1, 1000);
    for (c, setup) in [
        (&[][..], None),
        (&content[..], None),
        (&content[..], Some(Setup::A)),
    ] {
        let d = test_simd_dict(c, None, None, Some(&record_entries())).0;
        let rd = ref_dict(&d);
        let _g = force_setup(setup);
        let mut ents = 0;
        for level in [
            Level::SuperFastSimd,
            Level::FastestSimd,
            Level::BalancedSimd,
        ] {
            let name = format!("content {}, setup {setup:?}, {level:?}", c.len());
            ents += check4(&d, &rd, &recs, &encode(&d, &recs, level), &name).ents;
        }
        assert!(ents > 0, "content {}, setup {setup:?}: no entries", c.len());
    }
}
