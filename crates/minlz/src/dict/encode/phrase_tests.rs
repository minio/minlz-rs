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

//! Ports of the type 5 parts of Go's `TestDictEncode*` (`dict_test.go`) and the seeds of
//! `FuzzDictEncodePhrases` (`fuzz_test.go`). Every block is checked with the reference decoder;
//! `tests/dict_fixtures.rs` compares the blocks with Go's. Go's tests also vary its `phraseKeys`,
//! which Rust doesn't have, and compare its Go and assembly encoders.

use super::tests::{
    LEVELS, SLOW, encode, new_dict, phrase_dict, record_entries, records, ref_dict,
};
use super::*;
use crate::block::format::put_uvarint;
use crate::block::max_encoded_len;
use crate::reference::{RefDict, decode_block_dict};

/// SplitMix64. Go's tests use math/rand; the exact values don't matter.
struct Rng(u64);

impl Rng {
    fn intn(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.intn(256) as u8).collect()
    }

    /// n bytes from an alphabet of a few, so entries share their first bytes. Go's
    /// `testDictContent`.
    fn content(&mut self, n: usize) -> Vec<u8> {
        const ALPHABET: &[u8] = b"aaabbcdef\x00\xff";
        (0..n)
            .map(|_| ALPHABET[self.intn(ALPHABET.len())])
            .collect()
    }

    /// n entries of every length. Go's `testDictEntries`.
    fn entries(&mut self, n: usize) -> Vec<Vec<u8>> {
        (0..n)
            .map(|i| {
                let l = match i {
                    0..10 => [0, 1, 2, 31, 32, 33, 63, 64, 0, 7][i],
                    _ => self.intn(65),
                };
                self.content(l)
            })
            .collect()
    }
}

/// Counts of the operations of a MinLZ block of type 5. Go's `testT5Stats`.
#[derive(Default, Debug)]
struct T5Stats {
    /// The entry operations by length value 25-28, and by their fused literals.
    vals: [usize; 4],
    lits: [usize; 5],
    /// The repeats right after a repeat.
    split: usize,
}

impl T5Stats {
    fn entries(&self) -> usize {
        self.vals.iter().sum()
    }
}

/// Counts the operations of b, the body of a valid MinLZ block of type 5. Go's `testT5Ops`, with
/// the walk of `testMinLZOps`.
fn t5_ops(b: &[u8]) -> T5Stats {
    let le = |s: usize, n: usize| (0..n).rev().fold(0, |v, i| v << 8 | b[s + i] as usize);
    let (mut st, mut prev_repeat, mut s) = (T5Stats::default(), false, 0);
    while s < b.len() {
        let tag = b[s] as usize;
        let mut repeat = false;
        match tag & 3 {
            0 => {
                let v = tag >> 3;
                if tag & 4 != 0 && (25..=28).contains(&v) {
                    // An entry: n bytes with the tag, and the fused literals of values 25 and 27.
                    let n = 1 + (v - 23) / 2;
                    let ll = if v & 1 != 0 {
                        (le(s + 1, n - 1) >> (8 * n - 10)) + 1
                    } else {
                        0
                    };
                    st.vals[v - 25] += 1;
                    st.lits[ll] += 1;
                    s += n + ll;
                } else {
                    let (n, h) = match v {
                        ..29 => (v + 1, 1),
                        _ => (30 + le(s + 1, v - 28), v - 27),
                    };
                    s += h;
                    if tag & 4 == 0 {
                        s += n;
                    } else {
                        repeat = true;
                    }
                }
            }
            1 => s += if tag >> 2 & 15 == 15 { 3 } else { 2 },
            2 => s += 3 + (tag >> 2).saturating_sub(60),
            _ if tag & 4 == 0 => s += 3 + (tag >> 3 & 3) + 1,
            _ => {
                let v = le(s, 4);
                s += 4 + (v >> 5 & 63).saturating_sub(60) + (v >> 3 & 3);
            }
        }
        st.split += usize::from(repeat && prev_repeat);
        prev_repeat = repeat;
    }
    st
}

/// Checks that block, which d encoded from src at level, is no larger than a stored block,
/// decodes to src with both decoders, and is of type 5 exactly when it has entries. A block of
/// type 3 at a level that takes entries decodes as one of type 5 too: it has no repeats of 26-29
/// bytes. Returns the counts of its operations. Go's `testPhraseCheck`.
fn check5(d: &Dict, rd: &RefDict, src: &[u8], block: &[u8], level: Level, name: &str) -> T5Stats {
    assert!(
        block.len() <= max_encoded_len(src.len()).unwrap(),
        "{name}: {} bytes encoded to {}",
        src.len(),
        block.len()
    );
    let mut out = Vec::new();
    match d.decode(&mut out, block) {
        Ok(()) => assert!(out == src, "{name}: the block decodes to other bytes"),
        Err(e) => panic!("{name}: {e}"),
    }
    match decode_block_dict(block, Some(rd)) {
        Ok(out) => assert!(out == src, "{name}: the reference decodes other bytes"),
        Err(e) => panic!("{name}: reference: {e}"),
    }
    let Some(b) = d.block_header(block).unwrap() else {
        return T5Stats::default();
    };
    if !d.uses_phrases(level) {
        assert_ne!(b.typ, MINLZ_PHRASE_BLOCK_TYPE, "{name}: block type");
        return T5Stats::default();
    }
    assert!(
        b.typ == MINLZ_DICT_BLOCK_TYPE || b.typ == MINLZ_PHRASE_BLOCK_TYPE,
        "{name}: block type {}",
        b.typ
    );
    let st = t5_ops(b.body);
    assert_eq!(
        st.entries() > 0,
        b.typ == MINLZ_PHRASE_BLOCK_TYPE,
        "{name}: block of type {} with {} entries",
        b.typ,
        st.entries()
    );
    if b.typ == MINLZ_DICT_BLOCK_TYPE {
        let mut t5 = vec![0];
        put_uvarint(
            &mut t5,
            (MINLZ_PHRASE_BLOCK_TYPE as u64) << 24 | b.size as u64,
        );
        t5.extend_from_slice(b.body);
        match decode_block_dict(&t5, Some(rd)) {
            Ok(out) => assert!(out == src, "{name}: as type 5, decodes to other bytes"),
            Err(e) => panic!("{name}: as type 5: {e}"),
        }
    }
    st
}

/// TestDictEncodePhrases: blocks of dictionaries with a phrase book decode at every level as
/// check5 checks, and setups C, A and F encode them alike. Setup B has tables of its own.
#[test]
#[cfg_attr(miri, ignore = "large blocks")]
fn encode_phrases() {
    let content = records(1, 32 << 10);
    let mut rng = Rng(1);
    let dicts = [
        (
            "records",
            phrase_dict(&content, Some(30 << 10), &record_entries()),
        ),
        ("no content", phrase_dict(&[], None, &record_entries())),
        (
            "all lengths",
            phrase_dict(&content[..3000], Some(2000), &rng.entries(300)),
        ),
        ("no entries", phrase_dict(&content, None, &[])),
    ];
    let recs = records(2, 1 << 20);
    let mut sizes = vec![16, 17, 100, 1 << 10, 4 << 10, 64 << 10];
    if !SLOW {
        sizes.push(1 << 20);
    }
    let mut ents = [0; 5];
    for (name, d) in &dicts {
        let rd = ref_dict(d);
        for &n in &sizes {
            let src = &recs[..n];
            for (l, level) in LEVELS.into_iter().enumerate() {
                if level == Level::Ultra && (n > 1 << 20 || SLOW && n > 64 << 10) {
                    continue;
                }
                let mut first = None;
                for setup in [Setup::C, Setup::A, Setup::F] {
                    let _g = force_setup(Some(setup));
                    let name = format!("{name}, {n} bytes, {level:?}, setup {setup:?}");
                    let b = encode(d, src, level);
                    let st = check5(d, &rd, src, &b, level, &name);
                    match &first {
                        None => {
                            ents[l] += usize::from(st.entries() > 0);
                            first = Some(b);
                        }
                        Some(f) => assert!(*f == b, "{name}: differs from setup C"),
                    }
                }
                let _g = force_setup(Some(Setup::B));
                if setup_for(level, n) == Setup::B {
                    let b = encode(d, src, level);
                    check5(
                        d,
                        &rd,
                        src,
                        &b,
                        level,
                        &format!("{name}, {n} bytes, setup B"),
                    );
                }
            }
        }
    }
    assert_eq!(ents[0], 0, "SuperFast wrote entries");
    for (level, n) in LEVELS.iter().zip(ents).skip(1) {
        assert!(n > 0, "{level:?} wrote no blocks with entries");
    }
}

/// TestDictEncodeSetupB: blocks of setup B, which encodes unlike the other setups, with contents of
/// up to 128 KiB, with and without a repeat position and a phrase book, in blocks of up to 64 KiB,
/// of new records and from the repeat position on, decode as check5 checks, and encode the same
/// again after a block of another size, with tables from the pools.
#[test]
#[cfg_attr(miri, ignore = "large blocks")]
fn encode_setup_b() {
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
    let book = record_entries();
    for cl in [0, 1, 300, 4 << 10, 64 << 10, crate::MAX_DICT_CONTENT_SIZE] {
        let content = records(1, cl);
        for rep in [None, Some(cl / 2)]
            .into_iter()
            .filter(|r| r.is_none_or(|r| r < cl))
        {
            for d in [new_dict(&content, rep), phrase_dict(&content, rep, &book)] {
                let rd = ref_dict(&d);
                for n in sizes {
                    let r = d.repeat().min(cl);
                    let at = [&content[cl - r..], &recs[..n]].concat()[..n].to_vec();
                    for src in [&recs[..n], &at[..]] {
                        for level in [Level::SuperFast, Level::Fastest, Level::Balanced] {
                            let name = format!(
                                "content {cl}, repeat {rep:?}, book {}, {n} bytes, {level:?}",
                                d.phrases().is_some()
                            );
                            let b = encode(&d, src, level);
                            check5(&d, &rd, src, &b, level, &name);
                            encode(&d, &recs[n / 3..], level);
                            assert!(encode(&d, src, level) == b, "{name}: the block changed");
                        }
                    }
                }
            }
        }
    }
}

/// TestDictEncodePhrasesLarge: blocks of type 5 at the fast levels in the classes of setup A for
/// up to 512K, 2M and 8M decode. After more than 64 KiB of literals, whose header takes 4 bytes,
/// entries of 7 bytes save nothing and those of 8 bytes save a byte. The largest block repeats its
/// start further back than a copy reaches.
#[test]
#[cfg_attr(miri, ignore = "large blocks")]
fn encode_phrases_large() {
    let mut rng = Rng(1);
    // Entries 0-255 don't occur, so the others take 3 bytes after the literals.
    let mut entries: Vec<Vec<u8>> = (0..256).map(|_| rng.bytes(8)).collect();
    entries.extend(record_entries());
    let mut src = records(3, 64 << 10);
    let mut ends = Vec::new();
    for i in 0..30 {
        // The search steps less than 1200 bytes at a time here, so it probes the entries of w.
        let (r, w, n) = (rng.bytes(70000), rng.bytes(1200), 7 + i % 2);
        entries.extend(w.windows(n).map(<[u8]>::to_vec));
        src.extend_from_slice(&r);
        src.extend_from_slice(&w);
        src.extend_from_slice(&r[..8 << 10]);
        ends.push(src.len());
    }
    src.extend_from_within(..64 << 10);
    let mut blocks = vec![&src[..ends[3]], &src[..ends[7]]];
    if !SLOW {
        blocks.push(&src);
    }
    let d = phrase_dict(&records(1, 32 << 10), None, &entries);
    let rd = ref_dict(&d);
    for src in blocks {
        for level in [Level::SuperFast, Level::Fastest, Level::Balanced] {
            let b = encode(&d, src, level);
            let name = format!("{level:?}, {} bytes", src.len());
            let st = check5(&d, &rd, src, &b, level, &name);
            assert_eq!(st.entries() > 0, level != Level::SuperFast, "{name}");
        }
    }
}

/// TestDictEncodeEntryFirst: Smallest and Ultra take an entry at the start of a block of a
/// dictionary without content, where no copy can start.
#[test]
#[cfg_attr(miri, ignore = "the tables of Smallest and Ultra")]
fn encode_entry_first() {
    let ent: Vec<u8> = (1..=64).collect();
    let d = phrase_dict(&[], None, std::slice::from_ref(&ent));
    let rd = ref_dict(&d);
    let recs = records(1, 4 << 10);
    for level in [Level::Smallest, Level::Ultra] {
        let rest = encode(&d, &recs, level);
        for src in [ent.clone(), [&ent[..], &recs].concat()] {
            let name = format!("{level:?}, {} bytes", src.len());
            let b = encode(&d, &src, level);
            check5(&d, &rd, &src, &b, level, &name);
            let want = 8 + rest.len() * (src.len() - ent.len()) / recs.len();
            assert!(
                b.len() <= want,
                "{name}: {} bytes, want at most {want}",
                b.len()
            );
        }
    }
}

/// TestDictEncodeEntryForms: Balanced, Smallest and Ultra write every form of entry operation
/// (`SPEC_DICT.md` 2.5): entries numbered below 64, 256 and 16384 and above, after 0 to 6
/// literals. No match covers them. The tables of Balanced have a slot for fewer hashes than the
/// book has entries, which the entries of the lowest numbers take, so it misses most of those of
/// 16384 and above. Those come before the entries below 64, which then follow their literals and
/// can't fuse 1-4 of them: Go's Balanced writes one by chance.
#[test]
#[cfg_attr(miri, ignore = "the tables of Smallest and Ultra")]
fn encode_entry_forms() {
    let mut rng = Rng(1);
    let entries: Vec<Vec<u8>> = (0..(1 << 14) + 64).map(|_| rng.bytes(12)).collect();
    let d = phrase_dict(&records(1, 4 << 10), None, &entries);
    let rd = ref_dict(&d);
    let mut src = Vec::new();
    let firsts = [0, 64, 256, 1 << 14];
    for i in 0..240 {
        src.extend(rng.bytes(i % 7));
        src.extend_from_slice(&entries[firsts[i % 4] + i / 4]);
    }
    for level in LEVELS {
        let b = encode(&d, &src, level);
        let st = check5(&d, &rd, &src, &b, level, &format!("{level:?}"));
        // Fastest searches every 3 bytes, so its entries don't follow every number of literals.
        if level == Level::SuperFast || level == Level::Fastest {
            continue;
        }
        let skip = usize::from(level == Level::Balanced);
        for (v, n) in st.vals.iter().enumerate().skip(skip) {
            assert!(*n > 0, "{level:?}: no entries of value {}", v + 25);
        }
        for (ll, n) in st.lits.iter().enumerate().skip(1) {
            assert!(*n > 0, "{level:?}: no entries with {ll} fused literals");
        }
    }
}

/// TestDictEncodeRepeatT5: blocks of type 5 have no repeats of 26-29 bytes, which take two
/// operations, and blocks of type 3 of a dictionary with a phrase book have none either.
#[test]
#[cfg_attr(miri, ignore = "the tables of Smallest and Ultra")]
fn encode_repeat_t5() {
    let mut rng = Rng(1);
    let entry = rng.bytes(16);
    // After an entry and 100 random bytes, each byte is the byte 100 before it, but for one every
    // 27-30: a literal, then a repeat of 26-29 bytes.
    let mut src = [&entry[..], &rng.bytes(100)].concat();
    for i in 0..300 {
        src.push(!src[src.len() - 100]);
        for _ in 0..26 + i % 4 {
            src.push(src[src.len() - 100]);
        }
    }
    for book in [entry.clone(), b"not in the block".to_vec()] {
        let d = phrase_dict(&records(1, 4 << 10), None, std::slice::from_ref(&book));
        let rd = ref_dict(&d);
        for level in LEVELS {
            let name = format!("{level:?}, entry {}", book == entry);
            let b = encode(&d, &src, level);
            let st = check5(&d, &rd, &src, &b, level, &name);
            let t5 = st.entries() > 0;
            if matches!(level, Level::Smallest | Level::Ultra) && book == entry {
                assert!(t5, "{name}: block of type 3");
            }
            assert!(!t5 || st.split > 0, "{name}: no repeats of 26-29 bytes");
        }
    }
}

/// TestDictEncodePhrasesConcurrent: threads that share a dictionary with a phrase book encode as
/// one does, also while they build its indexes.
#[test]
#[cfg_attr(miri, ignore = "threads")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn encode_phrases_concurrent() {
    let content = records(1, 32 << 10);
    let recs = records(2, 64 << 10);
    let srcs = [&recs[..100], &recs[100..5000], &recs[5000..]];
    let d = phrase_dict(&content, Some(1000), &record_entries());
    let want: Vec<Vec<u8>> = LEVELS
        .iter()
        .flat_map(|&l| srcs.iter().map(move |s| (l, s)))
        .map(|(l, s)| encode(&d, s, l))
        .collect();
    let d = phrase_dict(&content, Some(1000), &record_entries());
    std::thread::scope(|sc| {
        for g in 0..4 {
            let (d, want) = (&d, &want);
            sc.spawn(move || {
                for j in 0..want.len() {
                    let i = (j + g * 5) % want.len();
                    let (l, s) = (LEVELS[i / srcs.len()], srcs[i % srcs.len()]);
                    assert!(
                        encode(d, s, l) == want[i],
                        "{l:?}, block {}",
                        i % srcs.len()
                    );
                }
            });
        }
    });
}

/// The seeds of Go's `FuzzDictEncodePhrases`, without its `phraseKeys`, and random contents, phrase
/// books, blocks, repeat positions and setups: every classic level encodes a block that decodes
/// as check5 checks. The entries are the book cut at its zero bytes.
#[test]
#[cfg_attr(miri, ignore = "the tables of Smallest and Ultra")]
fn encode_phrases_cases() {
    let content = records(1, 4 << 10);
    let book = record_entries().join(&0);
    // Content, book, block, repeat position and setup.
    type Case = (Vec<u8>, Vec<u8>, Vec<u8>, Option<usize>, Option<Setup>);
    let mut cases: Vec<Case> = vec![
        (
            content.clone(),
            book.clone(),
            records(2, 2 << 10),
            Some(2999),
            None,
        ),
        (
            Vec::new(),
            book.clone(),
            records(3, 1 << 10),
            None,
            Some(Setup::C),
        ),
        (
            content[..20].to_vec(),
            b"abab\0ab\0ba\0\0b".to_vec(),
            b"ab".repeat(100),
            Some(18),
            Some(Setup::F),
        ),
        (
            content.clone(),
            Vec::new(),
            content[1000..3000].to_vec(),
            None,
            Some(Setup::A),
        ),
        (
            content.clone(),
            book.clone(),
            records(9, 2 << 10),
            Some(99),
            None,
        ),
        // Setup B.
        (
            content.clone(),
            book.clone(),
            records(5, 6 << 10),
            Some(999),
            Some(Setup::B),
        ),
        // Setup F without content.
        (
            Vec::new(),
            book.clone(),
            records(8, 1 << 10),
            None,
            Some(Setup::F),
        ),
        (
            content.clone(),
            book.clone(),
            records(6, 20 << 10),
            Some(1999),
            Some(Setup::C),
        ),
        (
            content.clone(),
            book.clone(),
            records(7, 30 << 10),
            Some(99),
            Some(Setup::F),
        ),
    ];
    // Blocks of entries without literals, and of entries that all have literals.
    let mut rng = Rng(10);
    let ents: Vec<Vec<u8>> = (0..200)
        .map(|_| {
            let n = 8 + rng.intn(30);
            (0..n).map(|_| b'a' + rng.intn(26) as u8).collect()
        })
        .collect();
    let (no_lits, mut lits) = (ents.concat(), Vec::new());
    for (i, e) in ents.iter().enumerate() {
        lits.extend_from_slice(&[b'A' + (i % 26) as u8, b'A' + (i / 26) as u8]);
        lits.extend_from_slice(e);
    }
    let ents_book = ents.join(&0);
    cases.push((
        content[..100].to_vec(),
        ents_book.clone(),
        no_lits.clone(),
        None,
        None,
    ));
    cases.push((Vec::new(), ents_book, lits, None, None));
    // Entries after more literals than a SIMD operation holds, and the last near the end.
    let (mut far, end) = (no_lits[..100].to_vec(), b"the end of it".to_vec());
    for (i, e) in ents.iter().enumerate().take(40) {
        for _ in 0..280 + i % 20 {
            far.push(b'A' + rng.intn(26) as u8);
        }
        far.extend_from_slice(e);
    }
    far.extend_from_slice(&end);
    let far_book = [&ents[..50], &[end]].concat().join(&0);
    cases.push((
        ents[..50].join(&b' '),
        far_book.clone(),
        far.clone(),
        Some(99),
        None,
    ));
    cases.push((Vec::new(), far_book, far, None, Some(Setup::A)));
    for i in 0..100 {
        let recs = records(i + 20, 24 << 10);
        let (cl, n) = (rng.intn(4 << 10), rng.intn(20 << 10));
        let c = recs[..cl].to_vec();
        let mut src = recs[cl..cl + n].to_vec();
        // Entries of the records, of their content, or of random bytes.
        let book: Vec<u8> = match rng.intn(3) {
            0 => record_entries()[..rng.intn(600) + 1].join(&0),
            1 => {
                let n = rng.intn(500);
                rng.entries(n).join(&0)
            }
            _ => (0..rng.intn(3000)).map(|_| b"ab\0"[rng.intn(3)]).collect(),
        };
        if rng.intn(4) == 0 {
            src.iter_mut()
                .step_by(rng.intn(16) + 1)
                .for_each(|b| *b = rng.intn(256) as u8);
        }
        let repeat = (cl > 0 && rng.intn(2) == 0).then(|| rng.intn(cl));
        let setup = [
            None,
            Some(Setup::C),
            Some(Setup::A),
            Some(Setup::F),
            Some(Setup::B),
        ];
        cases.push((c, book, src, repeat, setup[rng.intn(5)]));
    }
    for (c, book, src, repeat, setup) in cases {
        let entries: Vec<Vec<u8>> = book
            .split(|&b| b == 0)
            .take(65535)
            .map(|e| e[..e.len().min(64)].to_vec())
            .collect();
        let d = phrase_dict(&c, repeat, &entries);
        let rd = ref_dict(&d);
        let _g = force_setup(setup);
        for level in LEVELS {
            let name = format!(
                "content {}, {} entries, {} bytes, repeat {repeat:?}, setup {setup:?}, {level:?}",
                c.len(),
                entries.len(),
                src.len()
            );
            check5(&d, &rd, &src, &encode(&d, &src, level), level, &name);
        }
    }
}

/// A dictionary without a phrase book encodes as before: as one with a book at SuperFast, which
/// takes no entries.
#[test]
#[cfg_attr(miri, ignore = "the tables of Smallest and Ultra")]
fn super_fast_takes_no_entries() {
    let content = records(1, 8 << 10);
    let (plain, book) = (
        new_dict(&content, Some(100)),
        phrase_dict(&content, Some(100), &record_entries()),
    );
    for n in [100, 10 << 10, 100 << 10] {
        let src = records(2, n);
        assert!(
            encode(&plain, &src, Level::SuperFast) == encode(&book, &src, Level::SuperFast),
            "{n} bytes"
        );
    }
}
