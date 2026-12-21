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

//! SIMD blocks with a dictionary, types 2 and 4 (`SPEC_DICT.md` 2), and dictionary tables (1.3):
//! Go's `TestDictTables`, `TestDictDecodeSIMD`, `TestDictDecodeSIMDCases`,
//! `TestDictDecodeEntries`, `TestDictDecodeEntriesCases`, `TestDictDecodeSIMDHeader`
//! (`dict_test.go`), `TestSIMDEntStats` and `TestSIMDExecEntTail` (`decode-simd_test.go`), and
//! `FuzzDictDecodeSIMD` (`fuzz_test.go`) over seeds, the blocks of the Go fixtures and seeded
//! mutations of them. Every block decodes in place and after the content, which must agree.

use std::collections::HashMap;

use super::block::{lits_only_block, recode};
use super::fuzz::mutate;
use super::*;
use crate::block::dict_tests::reference_decode;
use crate::block::format::get_uvarint;
use crate::block::simd::decode::{
    Chunk, Ctx, decode_simd_dict, decode_simd_dict_at, ent_stats, off_stats,
};
use crate::block::simd::exec::{Book, Tier, exec_ent, simd_tiers};
use crate::block::simd::{MAX_LONG, OFF_TAB, PAD, simd_header_of};
use crate::dict::{
    Dict, DictTables, FORCE_PLACE, MAX_DICT_CONTENT_SIZE, PAD as DICT_PAD, decode_ways,
};
use crate::guard::Buffer;
use crate::pivco::kernel::Tier as PivcoTier;
use crate::{Error, Level, xxh3};

const FLAG_REPEAT: u8 = 1;
const FLAG_TABLES: u8 = 2;
const FLAG_PHRASES: u8 = 4;
const FLAG_COMMENT: u8 = 8;
/// The alphabet of the random operations and contents.
const ALPHABET: &[u8] = b"aaabbcdef\x00\xff";

pub(crate) type Tabs = [Vec<TestDictTab>; LITS + 1];

/// A stored MinLZ block of b, as dictionaries hold their sections.
fn stored(b: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    crate::block::encode_uncompressed(&mut v, b);
    v
}

/// A section of a dictionary: its uvarint size and its bytes.
fn section(b: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    put_uvarint(&mut v, b.len() as u64);
    v.extend_from_slice(b);
    v
}

/// Serializes a dictionary of flags, with the comment section comment and the sections after
/// it in rest, and its ID (SPEC_DICT.md 1.1).
fn dict_bytes(flags: u8, comment: &[u8], rest: &[u8]) -> Vec<u8> {
    let mut h = xxh3::Hasher::new();
    h.write(&[flags & !FLAG_COMMENT]);
    h.write(rest);
    [&h.sum64().to_le_bytes()[..], &[flags], comment, rest].concat()
}

/// Returns the tables section after its size, with the tables `tabs[k]` of stream k (Go
/// `testTables`).
fn test_tables(tabs: &Tabs) -> Vec<u8> {
    let mut b: Vec<u8> = tabs.iter().map(|ts| ts.len() as u8).collect();
    for t in tabs.iter().flatten() {
        b.push(t.mode as u8);
        b.extend(test_nibbles(&t.l));
    }
    b
}

/// Returns as many tables as a dictionary can have, which give every value of their stream a
/// code: in turn code and class lengths, for the literals the delta layout first, and other
/// codes for the last two (Go `testFullTables`).
pub(crate) fn full_tables() -> Tabs {
    let mut tabs = Tabs::default();
    for (k, ts) in tabs.iter_mut().enumerate() {
        for i in 0..4 - k / LITS {
            let mode = if k == LITS && i == 0 {
                DELTA_LENS
            } else {
                CLASS_LENS
            };
            let mut cl = test_class_lens(k, mode).0;
            let mut groups = cl.len();
            if k == TOK {
                (cl, groups) = (test_tok4_class_lens().0, 18);
            }
            if i >= 2 {
                // Every class or group length plus its longest in-class length stays within 11
                // bits.
                cl[..groups].reverse();
            }
            let mut t = TestDictTab { mode, l: cl };
            if (i + k) & 1 == 0 && mode != DELTA_LENS {
                let vals = if k == TOK { 200 } else { 2 * CODE_BYTES[k] };
                t = TestDictTab {
                    mode: CODE_LENS,
                    l: t.lens(k)[..vals].to_vec(),
                };
            }
            ts.push(t);
        }
    }
    tabs
}

/// Returns a dictionary of content, with the repeat position rep, the tables tabs and a phrase
/// book of entries if they are given, and the same for [`TestBuilder`] (Go `testSIMDDict`).
/// A SIMD block stores its comment.
pub(crate) fn test_simd_dict(
    content: &[u8],
    rep: Option<usize>,
    tabs: Option<&Tabs>,
    entries: Option<&[Vec<u8>]>,
) -> (Dict, Rc<TestDict>) {
    let (mut flags, mut rest) = (FLAG_COMMENT, Vec::new());
    let mut td = TestDict {
        content: content.to_vec(),
        rep: 1,
        entries: entries.unwrap_or_default().to_vec(),
        ..Default::default()
    };
    if let Some(r) = rep {
        flags |= FLAG_REPEAT;
        put_uvarint(&mut rest, r as u64);
        td.rep = content.len() - r;
    }
    if let Some(tabs) = tabs {
        flags |= FLAG_TABLES;
        rest.extend(section(&test_tables(tabs)));
        for (k, ts) in tabs.iter().enumerate() {
            for tab in ts {
                let mut t = pivco::Table::default();
                t.set_lengths(&tab.lens(k)).unwrap();
                td.tabs[k].push(t);
            }
        }
    }
    if let Some(e) = entries {
        flags |= FLAG_PHRASES;
        let mut book = (e.len() as u16).to_le_bytes().to_vec();
        book.extend(e.iter().map(|e| e.len() as u8));
        book.extend(e.concat());
        rest.extend(section(&stored(&book)));
    }
    rest.extend(stored(content));
    let mut comment = Vec::new();
    let text = "a test dictionary, é\nline 2".repeat(20);
    crate::encode(&mut comment, text.as_bytes(), Level::BalancedSimd).unwrap();
    let d = Dict::parse(&dict_bytes(flags, &section(&comment), &rest)).unwrap();
    (d, Rc::new(td))
}

/// Returns n bytes of [`ALPHABET`] (Go `testDictContent`).
fn test_dict_content(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).map(|_| ALPHABET[rng.intn(ALPHABET.len())]).collect()
}

/// Returns n entries of 0 to 64 bytes, with all lengths at the limits of the copies (Go
/// `testDictEntries`).
fn test_dict_entries(rng: &mut Rng, n: usize) -> Vec<Vec<u8>> {
    (0..n)
        .map(|i| {
            let l = [0, 1, 2, 31, 32, 33, 63, 64, 0, 7]
                .get(i)
                .copied()
                .unwrap_or_else(|| rng.intn(65));
            test_dict_content(rng, l)
        })
        .collect()
}

/// Makes ops valid in a block after a content of base bytes, with the first repeat offset rep
/// and entries: matches of more than 32 bytes have an offset of 32 or more after clamping, and
/// none starts at position 0. Every operation outputs a byte, so every chunk outputs as many
/// bytes as it has operations (Go `testDictFixOps`).
fn test_dict_fix_ops(ops: &mut [TestOp], base: usize, rep: usize, entries: &[Vec<u8>]) {
    let (mut p, mut last) = (base, rep);
    for o in ops {
        p += o.ll;
        if o.ent > 0 {
            let n = entries.get(o.ent - 1).map_or(0, Vec::len);
            p += n;
            if o.ll == 0 && n == 0 {
                // Entry 1 has a byte.
                o.ent = 2;
                p += 1;
            }
            continue;
        }
        if o.off != 0 {
            last = o.off;
        }
        let r = last.min(p);
        if r < MAX_LEN {
            o.ml = o.ml.min(MAX_LEN).min(r * MAX_LEN);
        }
        if o.ll == 0 && p > 0 {
            o.ml = o.ml.max(1);
        }
        p += o.ml;
    }
}

/// Returns a copy of b that ends at an inaccessible page of g.
fn guarded<'g>(g: &'g mut Buffer, b: &[u8]) -> &'g [u8] {
    let s = g.slice(b.len(), true);
    s.copy_from_slice(b);
    s
}

/// Copies of the content of a dictionary with its padding, and of its phrase book, against guard
/// pages, for [`decode_simd_dict_at`] (Go `testDictAt`): the content against the page after it
/// if after, else against the one before, and the phrase book against the page after it. The
/// padding after both holds junk, which the loops may read but must not use.
struct DictAt {
    cont: Buffer,
    book: Buffer,
    cl: usize,
    nb: Option<usize>,
    after: bool,
}

impl DictAt {
    fn new(d: &Dict, after: bool, seed: u64) -> DictAt {
        let cp = d.content().padded();
        let cl = d.content_size();
        let mut cont = Buffer::new(cp.len()).unwrap();
        let c = cont.slice(cp.len(), after);
        c[..cl].copy_from_slice(&cp[..cl]);
        junk(&mut c[cl..], seed);
        let bp = d.phrases().map_or(&[][..], |p| p.book());
        let mut book = Buffer::new(bp.len()).unwrap();
        let nb = d.phrases().map(|_| bp.len());
        if let Some(n) = nb {
            let b = book.slice(n, true);
            b[..n - DICT_PAD].copy_from_slice(&bp[..n - DICT_PAD]);
            junk(&mut b[n - DICT_PAD..], seed + 1);
        }
        DictAt {
            cont,
            book,
            cl,
            nb,
            after,
        }
    }

    /// Returns the content with its padding, and the phrase book with its padding.
    fn get(&mut self) -> (&[u8], Option<&[u8]>) {
        let c = self.cont.slice(self.cl + DICT_PAD, self.after);
        let b = self.nb.map(|n| &*self.book.slice(n, true));
        (c, b)
    }
}

#[track_caller]
fn check_output(got: &[u8], want: &[u8], what: &str) {
    if let Some(i) = got.iter().zip(want).position(|(g, w)| g != w) {
        panic!("{what}: mismatch at {i} of {}", want.len());
    }
    assert_eq!(got.len(), want.len(), "{what}: output size");
}

/// Decodes block with d in place and after the content: with `Dict::append_decoded`, and with
/// `decode_simd_dict_at` and the hash into a dst that ends at an inaccessible page, from a copy
/// of the block that ends at one, and with the content and phrase book against guard pages.
/// Checks the output, the hash and that the content stays (Go `testDictDecode`).
#[track_caller]
fn test_dict_decode(name: &str, d: &Dict, block: &[u8], want: &[u8]) {
    let (v, n) = get_uvarint(&block[1..]).unwrap();
    let phrases = v >> 24 == SIMD_PHRASE_BLOCK_TYPE as u64;
    let mut sg = Buffer::new(block.len()).unwrap();
    let src = guarded(&mut sg, &block[1 + n..]);
    let cont = d.content().bytes();
    let mut da = DictAt::new(d, block.len() & 1 == 0, block.len() as u64);
    let (gc, gb) = da.get();
    for in_place in [false, true] {
        let what = format!("{name}, in place {in_place}");
        FORCE_PLACE.set(Some(in_place));
        let mut got = b"prefix".to_vec();
        let res = d.append_decoded(&mut got, block);
        FORCE_PLACE.set(None);
        res.unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(&got[..6], b"prefix", "{what}");
        check_output(&got[6..], want, &what);
        let at = if in_place { 0 } else { cont.len() };
        let mut dg = Buffer::new(at + want.len()).unwrap();
        let dst = dg.slice(at + want.len(), true);
        dst[..at].copy_from_slice(&cont[..at]);
        dst[at..].fill(0xfe);
        let h = decode_simd_dict_at(dst, src, d, phrases, in_place, true, gc, gb)
            .unwrap_or_else(|e| panic!("{what}: decode_simd_dict: {e}"));
        assert!(dst[..at] == cont[..at], "{what}: content changed");
        check_output(&dst[at..], want, &what);
        assert_eq!(h, xxh3::hash(want), "{what}: hash");
    }
    let got = decode_ways(d, block).unwrap_or_else(|e| panic!("{name}: {e}"));
    check_output(&got, want, name);
    test_dict_reference(d, block, Some(want));
}

/// Checks that decoding block with d fails, in place and after the content, and keeps what dst
/// held before; that `decode_simd_dict` keeps the content in front of the output, if the header
/// is valid; and that both write nothing past dst (Go `testDictCorrupt`).
#[track_caller]
fn test_dict_corrupt(name: &str, d: &Dict, block: &[u8]) {
    let cont = d.content().bytes();
    for in_place in [false, true] {
        let what = format!("{name}, in place {in_place}");
        FORCE_PLACE.set(Some(in_place));
        let mut got = b"prefix".to_vec();
        let res = d.append_decoded(&mut got, block);
        FORCE_PLACE.set(None);
        assert!(matches!(res, Err(Error::Corrupt(_))), "{what}: {res:?}");
        assert_eq!(got, b"prefix", "{what}");
        let res = decode_ways(d, block);
        assert!(matches!(res, Err(Error::Corrupt(_))), "{what}: {res:?}");
        let Ok((size, typ, b)) = simd_header_of(&block[1..], true) else {
            continue;
        };
        let at = if in_place { 0 } else { cont.len() };
        let mut dg = Buffer::new(at + size).unwrap();
        let dst = dg.slice(at + size, true);
        dst[..at].copy_from_slice(&cont[..at]);
        let res = decode_simd_dict(dst, b, d, typ == SIMD_PHRASE_BLOCK_TYPE, in_place, true);
        assert!(res.is_err(), "{what}: decode_simd_dict");
        assert!(dst[..at] == cont[..at], "{what}: content changed");
    }
}

/// Checks block with the reference decoder for dictionaries: it decodes to want, or fails if want
/// is None (Go `testDictReference`).
#[track_caller]
fn test_dict_reference(d: &Dict, block: &[u8], want: Option<&[u8]>) {
    let got = reference_decode(d, block);
    assert_eq!(
        got.as_deref().ok(),
        want,
        "reference: {:?}",
        got.as_ref().err()
    );
}

/// Runs f on every tier, with the pivco tier of its instruction set, as `fuzz_tiers` pairs them:
/// the other pairs of [`simd_tiers`] run the same loops on the same streams. For loops over many
/// blocks.
fn paired_tiers(mut f: impl FnMut(Tier, PivcoTier)) {
    simd_tiers(|t, p| {
        let want = match t {
            Tier::Go => PivcoTier::Generic,
            Tier::Avx2 => PivcoTier::Avx2,
            Tier::Avx512 | Tier::Avx512Esc => PivcoTier::Avx512,
            Tier::Neon | Tier::NeonBatch => PivcoTier::Neon,
            Tier::Wasm => PivcoTier::Wasm,
        };
        if p == want || p == PivcoTier::Generic && !PivcoTier::tiers().contains(&want) {
            f(t, p);
        }
    });
}

/// Runs f on every tier as [`paired_tiers`] does, with the name of the tiers.
pub(crate) fn each_tier(mut f: impl FnMut(&str)) {
    paired_tiers(|t, p| f(&format!("{t:?}, pivco {p:?}")));
}

#[test]
#[cfg_attr(miri, ignore = "builds 20 pivco tables per dictionary")]
fn dict_tables() {
    let content = b"content";
    let tabs = full_tables();
    let (d, _) = test_simd_dict(content, None, Some(&tabs), None);
    let dt = d.tables().unwrap();
    assert_eq!(dt.counts(), [4, 4, 4, 4, 3]);
    assert_eq!(d.info().tables, [4, 4, 4, 4, 3]);
    for (k, ts) in tabs.iter().enumerate() {
        // Literal records select dictionary table i with mode 5+i, as 4 is the delta layout.
        let mode0 = 4 + usize::from(k == LITS);
        for (i, tab) in ts.iter().enumerate() {
            let t = dt.select(k, mode0 + i).unwrap();
            assert_eq!(
                t.lens(),
                &tab.lens(k),
                "stream {k} table {i} (mode {})",
                tab.mode
            );
        }
        if mode0 + ts.len() <= 7 {
            assert!(dt.select(k, mode0 + ts.len()).is_none(), "stream {k}");
        }
    }
    let (d, _) = test_simd_dict(content, None, None, None);
    assert!(d.tables().is_none(), "tables without the flag");
    let (d, _) = test_simd_dict(content, None, Some(&Tabs::default()), None);
    assert_eq!(
        d.tables().map(DictTables::counts),
        Some([0; 5]),
        "no tables"
    );

    // one returns tables of only table i of full_tables for stream k, changed by f.
    let one = |k: usize, i: usize, f: &dyn Fn(&mut TestDictTab)| {
        let mut tabs = Tabs::default();
        let mut tab = full_tables()[k][i].clone();
        f(&mut tab);
        tabs[k] = vec![tab];
        test_tables(&tabs)
    };
    // split gives value v of a code lengths table a code, by halving the code of value from.
    let split = |from: usize, v: usize| {
        move |t: &mut TestDictTab| {
            t.l[from] += 1;
            t.l[v] = t.l[from];
        }
    };
    let lone = |n: u8| {
        move |t: &mut TestDictTab| {
            t.l.fill(0);
            t.l[5] = n;
        }
    };
    let none = |_: &mut TestDictTab| {};
    let with = |k: usize, t: TestDictTab| {
        let mut tabs = full_tables();
        tabs[k].push(t);
        test_tables(&tabs)
    };
    let full = test_tables(&full_tables());
    let cases: Vec<(&str, Vec<u8>, bool)> = vec![
        ("empty", vec![], false),
        ("counts-short", vec![0; 4], false),
        ("counts", vec![0; 5], true),
        ("tokens-5", with(TOK, full_tables()[TOK][0].clone()), false),
        (
            "literals-4",
            with(LITS, full_tables()[LITS][0].clone()),
            false,
        ),
        ("full", full.clone(), true),
        ("trailing", [&full[..], &[0]].concat(), false),
        ("truncated", full[..full.len() - 1].to_vec(), false),
        ("mode-0", one(LL, 0, &|t| t.mode = STORED), false),
        ("mode-1", one(LL, 0, &|t| t.mode = CURRENT), false),
        (
            "mode-4-tokens",
            one(TOK, 1, &|t| t.mode = DELTA_LENS),
            false,
        ),
        (
            "mode-4-escapes",
            one(ESC, 1, &|t| {
                t.mode = DELTA_LENS;
                t.l.truncate(9);
            }),
            false,
        ),
        ("mode-5-literals", one(LITS, 1, &|t| t.mode = 5), false),
        ("tok-class", one(TOK, 1, &none), true),
        ("tok-class-group", one(TOK, 1, &|t| t.l[0] += 1), false),
        ("tok-class-flags", one(TOK, 1, &|t| t.l[20] += 1), false),
        ("tok-class-flags-32", one(TOK, 1, &|t| t.l[25] = 0), false),
        (
            "tok-class-entry-flag-1",
            one(TOK, 1, &|t| t.l[26..].copy_from_slice(&[1, 1, 0, 0])),
            false,
        ),
        (
            "tok-class-entry-flag-3",
            one(TOK, 1, &|t| t.l[26..].copy_from_slice(&[1, 0, 0, 1])),
            false,
        ),
        (
            "tok-class-entry-flags-2",
            one(TOK, 1, &|t| t.l[26..].copy_from_slice(&[2, 0, 2, 0])),
            false,
        ),
        (
            "tok-class-long",
            // A complete code of 18 groups, where group 10 (in-group lengths 3) has 11 bits, and
            // its flags 2.
            one(TOK, 1, &|t| {
                t.l[..18].copy_from_slice(&[
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 14, 15, 15, 15, 15,
                ])
            }),
            false,
        ),
        ("tok-code", one(TOK, 0, &none), true),
        ("tok-code-entry-bit-0", one(TOK, 0, &split(136, 137)), false),
        (
            "tok-code-entry-bit-0-199",
            one(TOK, 0, &split(198, 199)),
            false,
        ),
        ("tok-code-short", one(TOK, 0, &|t| t.l.truncate(136)), false),
        ("ll-code-0", one(LL, 1, &split(1, 0)), false),
        ("offc-code-0", one(OFFC, 0, &split(1, 0)), false),
        ("esc-code", one(ESC, 1, &none), true),
        ("esc-code-incomplete", one(ESC, 1, &|t| t.l[7] = 0), false),
        ("esc-code-12", one(ESC, 1, &|t| t.l[7] = 12), false),
        ("esc-code-lone-1", one(ESC, 1, &lone(1)), true),
        ("esc-code-lone-2", one(ESC, 1, &lone(2)), false),
        ("esc-class", one(ESC, 0, &none), true),
        ("ll-class-padding", one(LL, 0, &|t| t.l.push(1)), false),
        ("ll-class-incomplete", one(LL, 0, &|t| t.l[0] += 1), false),
        ("lits-delta", one(LITS, 0, &none), true),
        (
            "lits-delta-12-bits",
            // Class 7 has in-class length 7.
            one(LITS, 0, &|t| {
                t.l[..9].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 8])
            }),
            false,
        ),
    ];
    for (name, b, ok) in cases {
        let rest = [section(&b), stored(content)].concat();
        let res = Dict::parse(&dict_bytes(FLAG_TABLES, &[], &rest));
        assert_eq!(res.is_ok(), ok, "{name}: {res:?}");
    }
}

/// The class layout of type 4 tokens is SPEC_DICT.md 2.4's, and every in-class code is complete.
#[test]
fn tok4_layout_spec() {
    #[rustfmt::skip]
    let class: [u8; 50] = [
         0,  1,  1,  1,  2,  3,  4,  5,  6,  7,  7,  8,  8,  9,  9,  9,
         9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11,
        12, 13, 14, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 17, 17,
        17, 17,
    ];
    #[rustfmt::skip]
    let inlen: [u8; 50] = [
         0,  1,  2,  2,  0,  0,  0,  0,  0,  1,  1,  1,  1,  2,  2,  2,
         2,  3,  3,  3,  3,  3,  3,  3,  3,  2,  3,  3,  3,  3,  3,  3,
         0,  0,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,
         2,  2,
    ];
    let l = &TOK4_LAYOUT;
    assert_eq!(l.class[..50], class);
    assert_eq!(l.inlen[..50], inlen);
    assert!(l.class[50..].iter().all(|&c| c == 0xff));
    assert_eq!(l.n, 18);
    // Codes 0-33 are those of A.4.
    assert_eq!(l.class[..34], LAYOUTS[TOK].class[..34]);
    assert_eq!(l.inlen[..34], LAYOUTS[TOK].inlen[..34]);
    let mut kraft = [0f64; 18];
    for v in 0..50 {
        kraft[l.class[v] as usize] += 1.0 / (1u64 << l.inlen[v]) as f64;
    }
    assert_eq!(kraft, [1.0; 18]);
}

#[test]
#[cfg_attr(miri, ignore = "a million tokens, and no unsafe code")]
fn simd_ent_stats() {
    let mut rng = Rng(12);
    // (out, literals, new offsets, escapes, entries, raw bits of entries), and ok.
    let want = |tok: &[u8]| {
        let (mut s, mut ok) = ([0; 6], true);
        for &t in tok {
            let ml = (t >> 2) as usize;
            s[1] += (t as usize >> 1) & 1;
            if ml > MAX_LEN + 1 {
                s[4] += 1;
                s[5] += ml - 34;
                ok &= t & 1 == 0 && ml <= 49;
                continue;
            }
            s[0] += ml;
            s[2] += (t as usize & 1) ^ 1;
            s[3] += usize::from(ml == MAX_LEN + 1);
        }
        (s, ok)
    };
    let mut cases = Vec::new();
    for n in [
        0, 1, 15, 16, 31, 32, 33, 63, 64, 65, 128, 300, 2016, 2017, 4100,
    ] {
        // Escaped matches with literals and new offsets, entries of 15 bits with literals, and
        // the largest token.
        for v in [33 << 2 | 2, 49 << 2 | 2, 199] {
            cases.push(vec![v; n]);
        }
        for _ in 0..20 {
            let tok: Vec<u8> = (0..n)
                .map(|_| match rng.intn(50) {
                    0 => rng.intn(256) as u8,
                    _ => rng.intn(200) as u8,
                })
                .collect();
            cases.push(tok);
        }
    }
    // Go's simdTiers: the stats of each tier.
    for tier in Tier::tiers() {
        for (i, tok) in cases.iter().enumerate() {
            let (out, n_lit, n_off, n_esc, n_ent, bits, ok) = ent_stats(tier, tok);
            let (w, wok) = want(tok);
            let what = format!("{tier:?} case {i} ({} tokens)", tok.len());
            assert_eq!(ok, wok, "{what}");
            if ok {
                assert_eq!([out, n_lit, n_off, n_esc, n_ent, bits], w, "{what}");
            }
        }
    }
}

/// Fills b with junk from seed (Go `testJunk`).
fn junk(b: &mut [u8], seed: u64) {
    Rng(seed ^ 0x6a756e6b).read(b);
}

/// A context for [`Chunk::run_ent`] and [`exec_ent`] after a content of cl bytes, with the first
/// repeat offset rep, the content in place in cont (with its padding) if given, and book.
fn ent_ctx<'a>(cl: usize, rep: usize, cont: Option<&'a [u8]>, book: Option<Book<'a>>) -> Ctx<'a> {
    Ctx {
        dict: true,
        base: cl,
        rep,
        cont,
        tabs: None,
        book,
    }
}

/// A random chunk of a block with a dictionary, for [`simd_exec_ent_random`] (Go
/// `simdTestEntChunk`): its streams, the output position after it, its output without entries
/// and its entries.
#[derive(Default)]
struct EntChunk {
    s: [Vec<u8>; 5],
    d: usize,
    out: usize,
    n_ent: usize,
}

/// Returns a random chunk that starts at position d0 with repeat offset last, in a block whose
/// content has cl bytes (Go `simdTestEntOps`). With ents, it copies entries of book. Its offsets
/// favour the content, its end, clamping and overlaps, and its operations are valid, but with
/// bad, which may add matches of more than 32 bytes at offsets below 32.
#[allow(clippy::too_many_arguments)]
fn test_ent_ops(
    rng: &mut Rng,
    d0: usize,
    mut last: usize,
    cl: usize,
    book: &Book,
    ents: bool,
    flat: bool,
    bad: bool,
) -> EntChunk {
    let mut r = EntChunk::default();
    let mut d = d0;
    let (mut acc, mut nacc) = (0u64, 0);
    let mut add_raw = |s: &mut Vec<u8>, v: u64, n: usize| {
        acc |= v << nacc;
        nacc += n;
        while nacc >= 8 {
            s.push(acc as u8);
            acc >>= 8;
            nacc -= 8;
        }
    };
    let esc_len = |rng: &mut Rng, esc: &mut Vec<u8>| {
        let e = if rng.intn(3) == 0 {
            rng.intn(8)
        } else {
            rng.intn(256)
        };
        esc.push(e as u8);
        MAX_LEN + 1 + e
    };
    let [tok, ll, offc, esc, raw] = &mut r.s;
    // Few operations put more of them near the end of the output.
    let nops = [8, 40, 200][rng.intn(3)];
    for _ in 0..1 + rng.intn(nops) {
        let mut t = 0u8;
        if rng.intn(3) > 0 {
            t |= 2;
            let mut l = 1 + rng.intn(MAX_LEN + 1);
            if rng.intn(6) == 0 {
                l = MAX_LEN + 1;
            }
            ll.push(l as u8);
            if l > MAX_LEN {
                l = esc_len(rng, esc);
            }
            d += l;
            r.out += l;
        }
        if ents && rng.intn(3) == 0 {
            let n = if rng.intn(2) == 0 {
                rng.intn(9)
            } else {
                rng.intn(16)
            };
            let v = rng.intn(1 << n);
            add_raw(raw, v as u64, n);
            t |= ((34 + n) << 2) as u8;
            d += book.entry((1 << n) - 1 + v).1;
            r.n_ent += 1;
            tok.push(t);
            continue;
        }
        if rng.intn(4) > 0 {
            let off = match rng.intn(7) {
                0 => 1 + rng.intn(40),
                // Around the smallest offset of long matches.
                5 => MAX_LEN - 2 + rng.intn(4),
                // Near the end of the content.
                1 => (d + 1 + rng.intn(70)).saturating_sub(cl),
                // Anywhere in the content, or clamped.
                2 => (d + 1 + rng.intn(cl + 40)).saturating_sub(cl),
                3 => {
                    let b = rng.intn(24);
                    1 + rng.intn(1 << b)
                }
                _ => 1 + rng.intn(d.max(1)),
            }
            .clamp(1, (1 << 24) - 1);
            let (sym, v, n) = test_offset(off);
            offc.push(sym);
            add_raw(raw, v, n);
            last = off;
        } else {
            t |= 1;
        }
        let mut ml = if rng.intn(6) == 0 {
            MAX_LEN + 1
        } else {
            rng.intn(MAX_LEN + 2)
        };
        let rr = if flat {
            last.max(ml.min(MAX_LEN)).min(d)
        } else {
            last.min(d)
        };
        if ml > MAX_LEN && rr < MAX_LEN && !(bad && rng.intn(8) == 0) {
            ml = MAX_LEN;
        }
        if rr == 0 {
            ml = 0;
        }
        t |= (ml << 2) as u8;
        if ml > MAX_LEN {
            ml = esc_len(rng, esc);
        }
        d += ml;
        r.out += ml;
        tok.push(t);
    }
    if nacc > 0 {
        raw.push(acc as u8);
    }
    r.d = d;
    r
}

/// Compares [`Chunk::run_ent`], which runs the entry loops of the tier for chunks with entries
/// and for blocks whose content stays in place, with [`exec_ent`] on random chunks: entries of
/// every length and number, and matches and delta references that reach the content, its end and
/// before it, up to the end of the output or with room after it (Go `TestSIMDExecEntRandom`).
/// The output, the content and the phrase book are against guard pages, and the bytes after the
/// content and the phrase book that the loops may read hold junk.
#[test]
#[cfg_attr(miri, ignore = "thousands of chunks")]
fn simd_exec_ent_random() {
    let mut rng = Rng(10);
    let entries = test_dict_entries(&mut rng, 300);
    let (d, _) = test_simd_dict(b"", None, None, Some(&entries));
    let ph = d.phrases().unwrap();
    const MAX_OUT: usize = 200 * 2 * (MAX_LONG + 64);
    let mut dst_g = Buffer::new(MAX_DICT_CONTENT_SIZE + MAX_OUT).unwrap();
    let mut cont_g = Buffer::new(MAX_DICT_CONTENT_SIZE + DICT_PAD).unwrap();
    let mut book_g = Buffer::new(ph.book().len()).unwrap();
    let bk = book_g.slice(ph.book().len(), true);
    let nb = ph.book().len() - DICT_PAD;
    bk[..nb].copy_from_slice(&ph.book()[..nb]);
    junk(&mut bk[nb..], 1);
    let book = Book::at(ph, bk);
    let mut lits = vec![0u8; 200 * MAX_LONG + PAD];
    let pad = |b: &[u8]| [b, &[0; PAD]].concat();
    let cases = if cfg!(debug_assertions) { 3000 } else { 6000 };
    for tier in Tier::tiers() {
        // The chunks the entry loops run operations of, with the content copied and in place:
        // on AVX-512, only the first take the AVX-512 loops.
        let mut ran = [0; 2];
        for i in 0..cases {
            let in_place = i & 1 == 1;
            let sizes = [0, 1, 5, 31, 32, 33, 64, 100, 1000, 5000, 70000];
            let mut cl = *sizes
                .get(rng.intn(sizes.len() + 1))
                .unwrap_or(&MAX_DICT_CONTENT_SIZE);
            if in_place && cl == 0 {
                cl = 1 + rng.intn(100);
            }
            let ents = !in_place || i & 2 != 0;
            let last = 1 + rng.intn(cl.max(1));
            let (flat, bad) = (i % 5 == 2, i % 7 == 3);
            let r = test_ent_ops(&mut rng, cl, last, cl, &book, ents, flat, bad);
            let [tok, ll, offc, esc, raw] = &r.s;
            let (ptok, pll, poff, pesc, praw) = (
                pad(tok),
                pad(ll),
                pad(offc),
                pad(esc),
                [&raw[..], &[0; 8]].concat(),
            );
            let c = Chunk {
                tok: &ptok,
                ll: &pll,
                offc: &poff,
                esc: &pesc,
                raw: &praw,
                n_tok: tok.len(),
                n_ll: ll.len(),
                n_off: offc.len(),
                n_esc: esc.len(),
                bits: off_stats(Tier::Go, offc).0 + ent_stats(Tier::Go, tok).5,
                delta: i % 3 != 0,
                flat,
            };
            rng.read(&mut lits);
            // The output ends at the end of the chunk, later, or before it but after its output
            // without entries, which the decoder checks before it runs the chunk.
            let mut size = r.d - cl;
            match i % 4 {
                2 => size += rng.intn(300),
                3 => size = r.out + rng.intn((size - r.out).max(1)),
                _ => {}
            }
            let size = size.max(1);
            let content = test_dict_content(&mut rng, cl);
            let (cont, at) = if in_place {
                let cb = cont_g.slice(cl + DICT_PAD, i & 4 == 0);
                cb[..cl].copy_from_slice(&content);
                junk(&mut cb[cl..], i as u64);
                (Some(&*cb), 0)
            } else {
                (None, cl)
            };
            let bk = ents.then_some(book);
            let cx = ent_ctx(cl, last, cont, bk);
            let dst = dst_g.slice(at + size, true);
            dst[..at].copy_from_slice(&content[..at]);
            junk(&mut dst[at..], i as u64);
            let mut want = dst.to_vec();
            let st0 = [cl, 0, last, 0];
            let (mut sw, mut sg) = (st0, st0);
            exec_ent(
                &mut want,
                &cx,
                &lits,
                &c,
                0,
                c.n_tok,
                [0; 4],
                usize::MAX,
                &mut sw,
            );
            // SAFETY: the tier comes from Tier::tiers, the counts are those of the streams, and
            // lits holds PAD bytes after any literals the chunk uses.
            if unsafe { c.run_ent(tier, dst, &cx, &lits, r.out, r.n_ent, &mut sg) } > 0 {
                ran[i & 1] += 1;
            }
            let what = format!(
                "{tier:?} case {i} (in place {in_place}, content {cl}, delta {}, flat {flat}, {} operations)",
                c.delta, c.n_tok
            );
            assert_eq!(sw[3] != 0, sg[3] != 0, "{what}: error {sg:?}, want {sw:?}");
            // The loops may write past the operations.
            let e = sw[0] - cl + at;
            if sw[3] == 0 {
                assert_eq!(sg, sw, "{what}: state");
                check_output(&dst[..e], &want[..e], &what);
            }
        }
        assert!(
            !ent_tiers().contains(&tier) || ran[0] > 0 && ran[1] > 0,
            "{tier:?}: the entry loops ran operations of {} chunks with the content copied and {} in place",
            ran[0],
            ran[1]
        );
    }
}

/// The usable tiers that have entry loops: [`Tier::exec_ent_asm`] runs none on the Go tier.
fn ent_tiers() -> Vec<Tier> {
    Tier::tiers()
        .into_iter()
        .filter(|&t| t != Tier::Go)
        .collect()
}

/// The entry loops of every tier keep to the memory rules for any stream bytes (see the module
/// docs of `exec`): they read the streams and the literals no further than [`exec_ent`] would,
/// entries and the content in place no further than their padding, and write nothing at the
/// end of the output or past it. Each buffer ends at a guard page there, the content and dst
/// start at one every other run, and the bytes are random: mostly valid tokens and lengths, so
/// runs reach past the first operations, with tokens above 199 and lengths above 33.
#[test]
#[cfg_attr(miri, ignore = "the vector loops don't run under Miri")]
fn simd_exec_ent_any_bytes() {
    let mut rng = Rng(13);
    let entries = test_dict_entries(&mut rng, 70);
    let (d, _) = test_simd_dict(b"", None, None, Some(&entries));
    let ph = d.phrases().unwrap();
    let mut g: [Buffer; 9] = core::array::from_fn(|_| Buffer::new(1 << 18).unwrap());
    let [gt, gl, go, ge, gr, gd, gs, gc, gb] = &mut g;
    let bk = gb.slice(ph.book().len(), true);
    bk.copy_from_slice(ph.book());
    let book = Book::at(ph, bk);
    let tiers = ent_tiers();
    // The operations each tier ran.
    let mut ran = vec![0; tiers.len()];
    for i in 0..20000 {
        let (delta, flat, in_place, ents) = (i & 1 != 0, i & 2 != 0, i & 4 != 0, i & 8 != 0);
        let n = 1 + rng.intn(100);
        let mut v = [
            vec![0u8; n + 7],
            vec![0; 1000],
            vec![0; 1000],
            vec![0; 1000],
        ];
        for s in &mut v {
            rng.read(s);
        }
        if i & 16 != 0 {
            v[0].iter_mut()
                .for_each(|t| *t %= if ents { 200 } else { 136 });
            v[1].iter_mut().for_each(|l| *l %= 34);
        }
        if !ents {
            // Blocks of type 2 have no entries: the stats reject their tokens from 136 up.
            v[0].iter_mut().for_each(|t| *t %= 136);
        }
        // What exec_ent reads: literal lengths, offset symbols, escapes and raw bits, and the
        // literals.
        let (mut li, mut oi, mut gi, mut bits, mut nl) = (0, 0, 0, 0, 0);
        for &t in &v[0][..n] {
            let t = usize::from(t);
            if t & 2 != 0 {
                let mut l = usize::from(v[1][li]);
                li += 1;
                if l > MAX_LEN {
                    l += usize::from(v[3][gi]);
                    gi += 1;
                }
                nl += l;
            }
            let ml = t >> 2;
            if ml > MAX_LEN + 1 {
                bits += ml - 34;
                continue;
            }
            if t & 1 == 0 {
                bits += (OFF_TAB[usize::from(v[2][oi])] >> 24) as usize;
                oi += 1;
            }
            if ml > MAX_LEN {
                gi += 1;
            }
        }
        let mut raw = vec![0; bits / 8 + 8];
        rng.read(&mut raw);
        let mut lv = vec![0; nl + PAD];
        rng.read(&mut lv);
        let at = |g: &mut Buffer, b: &[u8], end: bool| -> *const u8 {
            let s = g.slice(b.len(), end);
            s.copy_from_slice(b);
            s.as_ptr()
        };
        let cl = if in_place { 1 + rng.intn(3000) } else { 0 };
        let start = cl.max(if flat { MAX_LEN } else { 1 }) + rng.intn(100);
        let size = start - cl + 96 + rng.intn(3000);
        let ptrs = [
            at(gt, &v[0], true),
            at(gl, &v[1][..li + 8], true),
            at(go, &v[2][..oi + 8], true),
            at(ge, &v[3][..gi], true),
            at(gr, &raw, true),
            at(gs, &lv, true),
        ];
        let mut cont = vec![0; cl + DICT_PAD];
        rng.read(&mut cont);
        let cp = at(gc, &cont, i & 32 != 0);
        for (ti, &tier) in tiers.iter().enumerate() {
            // SAFETY: the buffers above hold what their slices say.
            let (tok, ll, offc, esc, rw, lits, cont) = unsafe {
                use core::slice::from_raw_parts as sl;
                (
                    sl(ptrs[0], n + 7),
                    sl(ptrs[1], li + 8),
                    sl(ptrs[2], oi + 8),
                    sl(ptrs[3], gi),
                    sl(ptrs[4], raw.len()),
                    sl(ptrs[5], lv.len()),
                    sl(cp, cont.len()),
                )
            };
            let c = Chunk {
                tok,
                ll,
                offc,
                esc,
                raw: rw,
                n_tok: n,
                n_ll: li,
                n_off: oi,
                n_esc: gi,
                bits,
                delta,
                flat,
            };
            let cx = ent_ctx(cl, 1, in_place.then_some(cont), ents.then_some(book));
            let o = cx.o();
            let dst = gd.slice(size, i & 64 != 0);
            rng.read(dst);
            let mut st = [start, 0, 1 + rng.intn(1 << 20), 0];
            // SAFETY: the tier comes from Tier::tiers, and the streams, literals, content and
            // book hold what exec_ent reads for these operations, as the memory rules say.
            let k =
                unsafe { tier.exec_ent_asm(dst, &cx, lits, &c, 0, n, [0; 4], o + size, &mut st) };
            assert!(
                k <= n && st[0] <= o + size && st[1] <= nl,
                "{tier:?} case {i}: ran {k}, state {st:?}, end {}",
                o + size
            );
            ran[ti] += k;
        }
    }
    for (t, r) in tiers.iter().zip(ran) {
        assert!(r > 100000, "{t:?}: ran {r} operations");
    }
}

/// The entry loops refuse runs of chunks with the no-overlap flag that start before position
/// [`MAX_LEN`], which [`Chunk::run_ent`] leaves to [`exec_ent`]: the batches of the AVX-512
/// loops would raise this repeat's offset to 20 at position 5, and copy from before dst.
#[test]
#[cfg_attr(miri, ignore = "the vector loops don't run under Miri")]
#[cfg_attr(target_arch = "wasm32", ignore = "requires panic = unwind")]
fn simd_exec_ent_flat_head() {
    let (tok, z) = ([20 << 2 | 1, 0, 0, 0, 0, 0, 0, 0], [0u8; 8]);
    let c = Chunk {
        tok: &tok,
        ll: &z,
        offc: &z,
        esc: &[],
        raw: &z,
        n_tok: 1,
        n_ll: 0,
        n_off: 0,
        n_esc: 0,
        bits: 0,
        delta: false,
        flat: true,
    };
    let cx = ent_ctx(0, 1, None, None);
    let lits = [0; PAD];
    for tier in ent_tiers() {
        let mut dst = vec![0; 4096];
        let mut st = [5, 0, 3, 0];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: the tier comes from Tier::tiers, and the streams and literals hold what
            // the operation reads; it only starts too early, which the loops check first.
            unsafe { tier.exec_ent_asm(&mut dst, &cx, &lits, &c, 0, 1, [0; 4], 4096, &mut st) }
        }));
        assert!(r.is_err(), "{tier:?} ran to {st:?}");
    }
}

/// Moves the end of the output over the last operations of chunks with entries, which end with
/// long literals and long matches, so the limits of the entry loops and the exact ends of their
/// copies meet each of them. With the content in place, the last matches also reach the
/// content (Go `TestSIMDExecEntTail`). Every tier's [`Chunk::run_ent`] must agree with
/// [`exec_ent`], which must agree with itself in both layouts and with the operations as
/// specified.
#[test]
#[cfg_attr(miri, ignore = "thousands of chunk runs")]
fn simd_exec_ent_tail() {
    let mut rng = Rng(11);
    let entries = test_dict_entries(&mut rng, 40);
    const CL: usize = 5000;
    let content = test_dict_content(&mut rng, CL);
    let (d, td) = test_simd_dict(&content, None, None, Some(&entries));
    let book = Book::new(d.phrases().unwrap());
    let tiers = Tier::tiers();
    let mut lits = vec![0; 1 << 16];
    rng.read(&mut lits);
    let pad = |b: &[u8]| [b, &[0; PAD]].concat();
    // Writes past the output fault.
    let mut g = Buffer::new(1 << 16).unwrap();
    let ends: [&[TestOp]; 6] = [
        &[op(200, 200, 300)],
        &[op(5, 288, 40)],
        &[ent(100, 8)],
        &[op(288, 4, 9)],
        &[op(0, 150, 150), op(70, 90, 4000)],
        &[op(1, 200, 2000), op(0, 100, 1500)],
    ];
    for (i, end) in ends.iter().enumerate() {
        let mut ops = vec![op(40, 50, 1000)];
        for j in 0..30 {
            ops.extend([ent(j % 5, 1 + j % entries.len()), op(3, 20 + j, 100 + j)]);
        }
        ops.extend_from_slice(end);
        let v = test_values(&ops);
        let (tok, ll, offc, esc) = (pad(&v[TOK]), pad(&v[LL]), pad(&v[OFFC]), pad(&v[ESC]));
        let raw = pad(&v[4]);
        let (mut out, mut size, mut n_ent) = (0, 0, 0);
        for o in &ops {
            out += o.ll;
            if o.ent > 0 {
                size += entries[o.ent - 1].len();
                n_ent += 1;
            } else {
                out += o.ml;
            }
        }
        size += out;
        for flags in 0..4 {
            let (delta, flat) = (flags & 1 != 0, flags & 2 != 0);
            let c = Chunk {
                tok: &tok,
                ll: &ll,
                offc: &offc,
                esc: &esc,
                raw: &raw,
                n_tok: v[TOK].len(),
                n_ll: v[LL].len(),
                n_off: v[OFFC].len(),
                n_esc: v[ESC].len(),
                bits: off_stats(Tier::Go, &v[OFFC]).0 + ent_stats(Tier::Go, &v[TOK]).5,
                delta,
                flat,
            };
            let want = (!delta).then(|| test_run(Some(&*td), &ops, &lits, ops.len(), flat as u64));
            for n in out.max(size - 400)..=size + 5 {
                let what = format!("chunk {i}, delta {delta}, flat {flat}, size {n} of {size}");
                let mut first = None;
                for in_place in [false, true] {
                    let at = if in_place { 0 } else { CL };
                    let cont = in_place.then(|| d.content().padded());
                    let cx = ent_ctx(CL, 1, cont, Some(book));
                    let mut dw = vec![0; at + n];
                    dw[..at].copy_from_slice(&content[..at]);
                    let mut st = [CL, 0, 1, 0];
                    exec_ent(
                        &mut dw,
                        &cx,
                        &lits,
                        &c,
                        0,
                        c.n_tok,
                        [0; 4],
                        usize::MAX,
                        &mut st,
                    );
                    assert_eq!(st[3] == 0, n >= size, "{what}, in place {in_place}: error");
                    for &tier in &tiers {
                        // Writes past the output fault.
                        let dst = g.slice(at + n, true);
                        dst[..at].copy_from_slice(&content[..at]);
                        dst[at..].fill(0);
                        let mut sg = [CL, 0, 1, 0];
                        // SAFETY: the tier comes from Tier::tiers, the counts are those of the
                        // streams, and lits holds the literals of the chunk and more.
                        unsafe { c.run_ent(tier, dst, &cx, &lits, out, n_ent, &mut sg) };
                        let w = format!("{what}, in place {in_place}, {tier:?}");
                        assert_eq!(sg[3] != 0, st[3] != 0, "{w}: error {sg:?}");
                        if st[3] == 0 {
                            assert_eq!(sg, st, "{w}: state");
                            check_output(&dst[..at + size], &dw[..at + size], &w);
                        }
                    }
                    if st[3] != 0 {
                        continue;
                    }
                    assert_eq!(st[0], CL + size, "{what}, in place {in_place}: end");
                    let got = dw[at..at + size].to_vec();
                    if let Some(w) = &want {
                        check_output(&got, &w[..size], &format!("{what}, in place {in_place}"));
                    }
                    match &first {
                        None => first = Some((st, got)),
                        Some(f) => assert!(*f == (st, got), "{what}: layouts differ"),
                    }
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "hundreds of blocks of up to 2000 operations")]
fn dict_decode_simd() {
    let mut rng = Rng(1);
    let mut b = TestBuilder::default();
    // Modes 4-7 select dictionary tables, which don't become current: mode 1 takes the table of
    // an earlier chunk.
    let modes = [CODE_LENS, 4, CURRENT, 5, CLASS_LENS, 6, CURRENT, 7, STORED];
    let lit_modes = [
        5, CODE_LENS, 6, CURRENT, 7, DELTA_LENS, CURRENT, CLASS_LENS, STORED,
    ];
    let mut blocks = Vec::new();
    let mut n = 0;
    // Contents around the limits of the decoder: none, below and at 32 bytes, and past the 64 KB
    // of 16-bit offsets.
    for size in [0, 1, 31, 32, 1000, 70000] {
        let content = test_dict_content(&mut rng, size);
        for rep in [None, Some(size / 3)] {
            if rep.is_some_and(|r| r >= size) {
                continue;
            }
            for tabs in [None, Some(full_tables())] {
                let (d, td) = test_simd_dict(&content, rep, tabs.as_ref(), None);
                for i in 0..4 {
                    n += 1;
                    let nops = 1 + rng.intn(2000);
                    let max_off = 1 << rng.intn(18);
                    let (mut ops, lits) = test_ops(&mut rng, nops, ALPHABET, 288, max_off);
                    let mut tb = TestBlock {
                        lits,
                        limit: rng.intn(7),
                        chunk: 1 + rng.intn(700),
                        lit_block: 1 + rng.intn(9000),
                        modes: vec![STORED, CODE_LENS, CURRENT, CLASS_LENS],
                        lit_modes: vec![STORED, CODE_LENS, DELTA_LENS],
                        dict: Some(td.clone()),
                        ..Default::default()
                    };
                    // Every operation outputs a byte, so every chunk outputs at least as many
                    // bytes as it has operations.
                    for o in ops.iter_mut().filter(|o| o.ll == 0) {
                        o.ml = o.ml.max(1);
                    }
                    if i & 1 == 1 {
                        // The first operation has no literals. Without content, it outputs
                        // nothing.
                        let mut o = op(0, 1 + rng.intn(MAX_LEN), 1 + rng.intn(100));
                        if size == 0 {
                            o.ml = 0;
                            ops[0].ml = ops[0].ml.max(1);
                            tb.chunk = tb.chunk.max(2);
                        }
                        ops.insert(0, o);
                    }
                    tb.ops = ops;
                    // At most 128 chunks, with room for the operations test_pad adds.
                    tb.chunk = tb.chunk.max(tb.ops.len() / 100 + 1).min(1024 << tb.limit);
                    if tabs.is_some() {
                        tb.modes = modes[n % modes.len()..].to_vec();
                        tb.lit_modes = lit_modes[n % lit_modes.len()..].to_vec();
                    }
                    if n % 3 == 1 {
                        tb.delta = rng.uint64();
                    }
                    if n % 4 >= 2 {
                        tb.flat = (n as u64).wrapping_mul(0x9e3779b97f4a7c15);
                    }
                    let (e, want) = test_pad(&mut b, &mut tb);
                    let name = format!("{size}-{rep:?}-{}-{i}", tabs.is_some());
                    blocks.push((name, d.clone(), e.bytes(), want));
                }
            }
        }
    }
    simd_tiers(|tier, pv| {
        for (name, d, block, want) in &blocks {
            test_dict_decode(&format!("{name} {tier:?} {pv:?}"), d, block, want);
        }
    });
}

/// Blocks with a dictionary but without operations decode their literal blocks straight to the
/// output (Go `direct`), in place and after the content, with the tables of the dictionary too.
/// They need literal blocks, as they have output, and must read all of them.
#[test]
#[cfg_attr(miri, ignore = "builds 20 pivco tables per dictionary")]
fn dict_lits_only() {
    let mut rng = Rng(16);
    let content = test_dict_content(&mut rng, 300);
    let (full, ftd) = test_simd_dict(&content, Some(100), Some(&full_tables()), None);
    let (empty, etd) = test_simd_dict(&[], None, Some(&full_tables()), None);
    let entries = test_dict_entries(&mut rng, 20);
    let (book, btd) = test_simd_dict(&content, None, None, Some(&entries));
    let lits: Vec<u8> = (0..20000).map(|_| b"abcdefgh"[rng.intn(8)]).collect();
    // Literal modes above DELTA_LENS select a table of the dictionary. Those and stored and
    // class lengths take short blocks, so the block saves 64 bytes.
    let modes = [
        STORED, CODE_LENS, 5, CURRENT, 6, CURRENT, 7, CURRENT, CLASS_LENS, CURRENT,
    ];
    let mut b = TestBuilder::default();
    let mut blocks = Vec::new();
    for (name, d, td, typ) in [
        ("tables", &full, &ftd, SIMD_DICT_BLOCK_TYPE),
        ("empty", &empty, &etd, SIMD_DICT_BLOCK_TYPE),
        ("phrases", &book, &btd, SIMD_PHRASE_BLOCK_TYPE),
    ] {
        b.dict = Some(td.clone());
        let mut e = lits_only_block(&mut b, &lits, &[77, 3000], |i| modes[i % modes.len()]);
        e.typ = typ as u64;
        blocks.push((name.to_string(), d, e.bytes(), true));
        let mut x = e.clone();
        x.lits.clear();
        blocks.push((format!("{name}, no literal blocks"), d, x.bytes(), false));
        x = e.clone();
        x.lit_extra = vec![0];
        blocks.push((format!("{name}, literal data left"), d, x.bytes(), false));
    }
    simd_tiers(|tier, pv| {
        for (name, d, block, ok) in &blocks {
            let what = format!("{name} ({tier:?}, pivco {pv:?})");
            if *ok {
                test_dict_decode(&what, d, block, &lits);
            } else {
                test_dict_reference(d, block, None);
                test_dict_corrupt(&what, d, block);
            }
        }
    });
}

/// A case of [`dict_decode_simd_cases`] and [`dict_decode_entries_cases`].
struct DCase<'a> {
    name: &'static str,
    d: &'a Dict,
    tb: TestBlock,
    ok: bool,
    /// Changes the block parts, and returns the output.
    change: Option<Change>,
}

type Change = Box<dyn Fn(&mut TestBuilder, &mut TestEnc, Vec<u8>) -> Vec<u8>>;

fn same(f: impl Fn(&mut TestEnc) + 'static) -> Option<Change> {
    Some(Box::new(move |_, e, want| {
        f(e);
        want
    }))
}

/// Builds the cases with typ, if not 0, and decodes them on every tier: those that are ok to
/// their output, the others to errors.
fn run_cases(cases: Vec<DCase>, typ: u64) {
    let mut b = TestBuilder::default();
    let blocks: Vec<_> = cases
        .into_iter()
        .map(|mut c| {
            if typ != 0 {
                c.tb.typ = typ;
            }
            let (mut e, mut want) = test_pad(&mut b, &mut c.tb);
            if let Some(f) = &c.change {
                want = f(&mut b, &mut e, want);
            }
            (c.name, c.d, e.bytes(), want, c.ok)
        })
        .collect();
    simd_tiers(|tier, pv| {
        for (name, d, block, want, ok) in &blocks {
            let what = format!("{name} ({tier:?}, pivco {pv:?})");
            if *ok {
                test_dict_decode(&what, d, block, want);
            } else {
                test_dict_reference(d, block, None);
                test_dict_corrupt(&what, d, block);
            }
        }
    });
}

#[test]
#[cfg_attr(miri, ignore = "slow under Miri")]
fn dict_decode_simd_cases() {
    let mut rng = Rng(2);
    let content = test_dict_content(&mut rng, 300);
    let (full, ftd) = test_simd_dict(&content, Some(100), Some(&full_tables()), None);
    let (plain, ptd) = test_simd_dict(&content, Some(100), None, None);
    let (empty, etd) = test_simd_dict(&[], None, Some(&full_tables()), None);
    let mut tok_only = Tabs::default();
    tok_only[TOK] = vec![full_tables()[TOK][0].clone()];
    let (some, std_) = test_simd_dict(&content, Some(100), Some(&tok_only), None);
    let lits = test_dict_content(&mut rng, 1000);
    let long = [op(40, 288, 32), op(0, 288, 0), op(0, 288, 0)];
    let then = |a: &[TestOp]| [a, &long].concat();
    let tb = |ops: Vec<TestOp>, td: &Rc<TestDict>| TestBlock {
        ops,
        lits: lits.clone(),
        dict: Some(td.clone()),
        ..Default::default()
    };
    let case = |name, d, tb, ok| DCase {
        name,
        d,
        tb,
        ok,
        change: None,
    };
    let cases = vec![
        // The output is all copies from the content, so the literal section is only R = 0
        // (SPEC_DICT.md 2.1).
        case(
            "no-literals",
            &plain,
            TestBlock {
                ops: vec![op(0, 288, 300), op(0, 32, 200)],
                dict: Some(ptd.clone()),
                ..Default::default()
            },
            true,
        ),
        // The repeat offset starts at the repeat position (2.1).
        case(
            "repeat-position",
            &plain,
            TestBlock {
                ops: vec![op(0, 200, 0)],
                dict: Some(ptd.clone()),
                ..Default::default()
            },
            true,
        ),
        case(
            "repeat-position-delta",
            &plain,
            TestBlock {
                delta: 1,
                ..tb(vec![op(50, 20, 0)], &ptd)
            },
            true,
        ),
        // The delta references of the first operation are bytes of the content (2.1).
        case(
            "first-delta",
            &plain,
            TestBlock {
                delta: 1,
                ..tb(vec![op(100, 20, 5)], &ptd)
            },
            true,
        ),
        case(
            "first-delta-flat",
            &plain,
            TestBlock {
                delta: 1,
                flat: 1,
                ..tb(vec![op(100, 20, 5)], &ptd)
            },
            true,
        ),
        // Without content, positions start at 0 as in type 1 blocks.
        case(
            "empty",
            &empty,
            TestBlock {
                delta: 1,
                ..tb(long.to_vec(), &etd)
            },
            true,
        ),
        case(
            "empty-flat",
            &empty,
            TestBlock {
                delta: 1,
                flat: 1,
                ..tb(long.to_vec(), &etd)
            },
            true,
        ),
        // An operation that outputs nothing at position 0 stores past it in the fast loops, so
        // position 0 no longer holds the 0 that the delta references of the next operation read
        // there (SPEC_DICT.md Appendix B, the empty-content trap).
        case(
            "empty-trap",
            &empty,
            TestBlock {
                delta: 1,
                ..tb(then(&[op(0, 0, 3)]), &etd)
            },
            true,
        ),
        case(
            "empty-trap-repeat",
            &empty,
            TestBlock {
                delta: 1,
                ..tb(then(&[op(0, 0, 0), op(0, 0, 40)]), &etd)
            },
            true,
        ),
        case(
            "empty-trap-chunks",
            &empty,
            TestBlock {
                delta: 3,
                chunk: 3,
                ..tb(then(&[op(0, 0, 0), op(0, 0, 9)]), &etd)
            },
            true,
        ),
        case(
            "empty-trap-flat",
            &empty,
            TestBlock {
                delta: 1,
                flat: 1,
                ..tb(then(&[op(0, 0, 3)]), &etd)
            },
            true,
        ),
        // A match of 1 byte or more must not start at position 0 (2.1, A.2).
        case(
            "empty-match-0",
            &empty,
            tb(then(&[op(0, 4, 3)]), &etd),
            false,
        ),
        case(
            "empty-match-0-later",
            &empty,
            tb(then(&[op(0, 0, 3), op(0, 1, 0)]), &etd),
            false,
        ),
        case(
            "empty-match-0-long",
            &empty,
            tb(then(&[op(0, 40, 3)]), &etd),
            false,
        ),
        case(
            "empty-match-0-flat",
            &empty,
            TestBlock {
                flat: 1,
                ..tb(then(&[op(0, 4, 3)]), &etd)
            },
            false,
        ),
        // Modes 4-7 select dictionary tables (2.3).
        case(
            "dict-modes",
            &full,
            TestBlock {
                modes: vec![4, 5, 6, 7],
                lit_modes: vec![5, 6, 7],
                chunk: 1,
                ..tb(long.to_vec(), &ftd)
            },
            true,
        ),
        // Dictionary tables don't become current: mode 1 then uses the table that chunk 0 set
        // (2.3).
        case(
            "dict-not-current",
            &full,
            TestBlock {
                modes: vec![CODE_LENS, 4, CURRENT],
                chunk: 1,
                ..tb(long.to_vec(), &ftd)
            },
            true,
        ),
        DCase {
            change: same(|e| e.chunks[1].s[TOK].mode = CURRENT),
            ..case(
                "dict-no-current",
                &full,
                TestBlock {
                    modes: vec![4],
                    chunk: 1,
                    ..tb(long.to_vec(), &ftd)
                },
                false,
            )
        },
        DCase {
            change: same(|e| e.lits[1].mode = CURRENT),
            ..case(
                "dict-no-current-lits",
                &full,
                TestBlock {
                    lit_modes: vec![5],
                    lit_block: 10,
                    ..tb(long.to_vec(), &ftd)
                },
                false,
            )
        },
        case(
            "dict-one-table",
            &some,
            TestBlock {
                modes: vec![4],
                ..tb(long.to_vec(), &std_)
            },
            true,
        ),
        // The dictionary must have the table selected (2.3, A.2).
        DCase {
            change: same(|e| e.chunks[0].s[TOK].mode = 5),
            ..case(
                "dict-missing-table",
                &some,
                TestBlock {
                    modes: vec![4],
                    ..tb(long.to_vec(), &std_)
                },
                false,
            )
        },
        DCase {
            change: same(|e| e.chunks[0].s[LL].mode = 4),
            ..case(
                "dict-missing-table-ll",
                &some,
                TestBlock {
                    modes: vec![4],
                    ..tb(long.to_vec(), &std_)
                },
                false,
            )
        },
        case(
            "dict-no-tables",
            &plain,
            TestBlock {
                modes: vec![7],
                ..tb(long.to_vec(), &ftd)
            },
            false,
        ),
        case(
            "dict-no-tables-lits",
            &plain,
            TestBlock {
                lit_modes: vec![5],
                ..tb(long.to_vec(), &ftd)
            },
            false,
        ),
        // The record entry of the offset bits keeps mode 0 (2.3).
        DCase {
            change: same(|e| e.chunks[0].s[4].mode = 4),
            ..case("offset-bits-mode", &full, tb(long.to_vec(), &ftd), false)
        },
        // Type 2 blocks keep tokens up to 135, also with a token table that has codes up to 199
        // (2.3, A.2).
        case(
            "token-136",
            &full,
            TestBlock {
                modes: vec![4],
                ..tb([&long[..], &[ent(0, 1)]].concat(), &ftd)
            },
            false,
        ),
        case(
            "token-136-stored",
            &full,
            tb([&long[..], &[ent(0, 1)]].concat(), &ftd),
            false,
        ),
    ];
    run_cases(cases, 0);
}

#[test]
#[cfg_attr(miri, ignore = "hundreds of blocks of up to 1500 operations")]
fn dict_decode_entries() {
    let mut rng = Rng(3);
    let mut b = TestBuilder::default();
    let entries = test_dict_entries(&mut rng, 40);
    let modes = [CODE_LENS, 4, CURRENT, 5, CLASS_LENS, 6, CURRENT, 7, STORED];
    let lit_modes = [
        5, CODE_LENS, 6, CURRENT, 7, DELTA_LENS, CURRENT, CLASS_LENS, STORED,
    ];
    let mut blocks = Vec::new();
    let mut n = 0;
    for size in [0, 1, 40, 5000] {
        let content = test_dict_content(&mut rng, size);
        for tabs in [None, Some(full_tables())] {
            let rep = (size / 2).checked_sub(1);
            let (d, td) = test_simd_dict(&content, rep, tabs.as_ref(), Some(&entries));
            for i in 0..6 {
                n += 1;
                let nops = 1 + rng.intn(1500);
                let max_off = 1 << rng.intn(16);
                let (mut ops, lits) = test_ops(&mut rng, nops, ALPHABET, 288, max_off);
                // Entries of the phrase book, numbers past its count, and up to 65534.
                for o in &mut ops {
                    match rng.intn(8) {
                        0..=2 => o.ent = 1 + rng.intn(entries.len()),
                        3 => o.ent = 1 + rng.intn((1 << 16) - 1),
                        _ => {}
                    }
                }
                if i & 1 == 1 {
                    // Without literals first: an entry may start at position 0.
                    ops.insert(0, ent(0, 3));
                }
                test_dict_fix_ops(&mut ops, size, td.rep, &entries);
                let limit = rng.intn(7);
                let mut tb = TestBlock {
                    ops,
                    lits,
                    limit,
                    chunk: 1 + rng.intn(500),
                    lit_block: 1 + rng.intn(9000),
                    modes: vec![STORED, CODE_LENS, CURRENT, CLASS_LENS],
                    lit_modes: vec![STORED, CODE_LENS],
                    dict: Some(td.clone()),
                    typ: SIMD_PHRASE_BLOCK_TYPE as u64,
                    ..Default::default()
                };
                tb.chunk = tb.chunk.max(tb.ops.len() / 100 + 1).min(1024 << limit);
                if tabs.is_some() {
                    tb.modes = modes[n % modes.len()..].to_vec();
                    tb.lit_modes = lit_modes[n % lit_modes.len()..].to_vec();
                }
                if n % 3 == 1 {
                    tb.delta = rng.uint64();
                }
                if n % 4 >= 2 {
                    tb.flat = (n as u64).wrapping_mul(0x9e3779b97f4a7c15);
                }
                let (e, want) = test_pad(&mut b, &mut tb);
                let name = format!("{size}-{}-{i}", tabs.is_some());
                blocks.push((name, d.clone(), e.bytes(), want));
            }
        }
    }
    simd_tiers(|tier, pv| {
        for (name, d, block, want) in &blocks {
            test_dict_decode(&format!("{name} {tier:?} {pv:?}"), d, block, want);
        }
    });
}

#[test]
#[cfg_attr(miri, ignore = "slow under Miri")]
fn dict_decode_entries_cases() {
    let mut rng = Rng(4);
    let entries = test_dict_entries(&mut rng, 300);
    let content = test_dict_content(&mut rng, 300);
    let (d, td) = test_simd_dict(&content, Some(100), Some(&full_tables()), Some(&entries));
    let (empty, etd) = test_simd_dict(&[], None, None, Some(&entries));
    let (none, ntd) = test_simd_dict(&[], None, None, Some(&[]));
    let lits = test_dict_content(&mut rng, 2000);
    let long = [op(40, 288, 32), op(0, 288, 0), op(0, 288, 0)];
    let then = |a: &[TestOp]| [&long, a].concat();
    let first = |a: &[TestOp]| [a, &long].concat();
    // bits has entries of 0-15 raw bits, between offsets of 1-16.
    let bits: Vec<TestOp> = (0..16)
        .flat_map(|n| {
            [
                ent(1, (1 << n) + n),
                op(1, 4, (1 << (n + 4)) + (1 << n) - 1),
            ]
        })
        .collect();
    let tb = |ops: Vec<TestOp>, td: &Rc<TestDict>| TestBlock {
        ops,
        lits: lits.clone(),
        dict: Some(td.clone()),
        ..Default::default()
    };
    let case = |name, d, tb, ok| DCase {
        name,
        d,
        tb,
        ok,
        change: None,
    };
    let full64 = 1 + entries.iter().position(|e| *e == entries[7]).unwrap();
    let tail = then(&[ent(5, full64), ent(0, full64), ent(0, full64)]);
    let tail_tb = |ops: Vec<TestOp>, n: usize| TestBlock {
        lits: lits[..n].to_vec(),
        ..tb(ops, &td)
    };
    // token_code codes the tokens of chunk 0 with code lengths that also give token v a code.
    let token_code = |v: usize| -> Option<Change> {
        Some(Box::new(
            move |b: &mut TestBuilder, e: &mut TestEnc, want: Vec<u8>| {
                let mut h = [0u64; 256];
                for &t in &e.chunks[0].vals[TOK] {
                    h[t as usize] += 1;
                }
                h[v] = 1;
                let mut lens = [0u8; 256];
                assert!(pivco::build_lengths(&h[..200], &mut lens));
                recode(b, e, TOK, CODE_LENS, test_nibbles(&lens[..200]), &lens);
                want
            },
        ))
    };
    let set_tok = |i: usize, v: u8| same(move |e| e.chunks[0].s[TOK].data[i] = v);
    let resize = |by: isize| -> Option<Change> {
        Some(Box::new(
            move |_: &mut TestBuilder, e: &mut TestEnc, mut want: Vec<u8>| {
                e.size = e.size.wrapping_add_signed(by);
                want.resize(e.size, 0);
                want
            },
        ))
    };
    let cases = vec![
        // Entry operations are not matches, and may start at position 0 (2.1).
        case("entry-first", &empty, tb(first(&[ent(0, 4)]), &etd), true),
        case(
            "entry-first-delta",
            &empty,
            TestBlock {
                delta: 1,
                ..tb(first(&[ent(0, 4)]), &etd)
            },
            true,
        ),
        // An entry of no bytes at position 0 stores 64 bytes past it, so position 0 doesn't hold
        // 0 for the delta references of the next operation (SPEC_DICT.md Appendix B).
        case(
            "entry-empty-first-delta",
            &empty,
            TestBlock {
                delta: 1,
                ..tb(first(&[ent(0, 1), ent(0, 1)]), &etd)
            },
            true,
        ),
        case(
            "entry-empty-first-delta-flat",
            &empty,
            TestBlock {
                delta: 1,
                flat: 1,
                ..tb(first(&[ent(0, 1)]), &etd)
            },
            true,
        ),
        case(
            "entry-empty-first-match",
            &empty,
            tb(first(&[ent(0, 1), op(0, 4, 2)]), &etd),
            false,
        ),
        // An entry number of the count or above copies nothing (1.4, A.2).
        case(
            "entry-past-count",
            &d,
            tb(then(&[ent(10, 1000)]), &td),
            true,
        ),
        case("entry-65534", &d, tb(then(&[ent(10, 65535)]), &td), true),
        case(
            "entry-no-entries",
            &none,
            tb(then(&[ent(10, 1), ent(1, 300)]), &ntd),
            true,
        ),
        // Entry numbers read their raw bits from the offset bits, in operation order (2.4).
        case("entry-bits", &d, tb(bits.clone(), &td), true),
        case(
            "entry-bits-delta-flat",
            &d,
            TestBlock {
                delta: 1,
                flat: 1,
                ..tb(bits.clone(), &td)
            },
            true,
        ),
        DCase {
            change: same(|e| {
                e.chunks[0].s[4].data.pop();
            }),
            ..case("entry-bits-short", &d, tb(bits.clone(), &td), false)
        },
        DCase {
            change: same(|e| e.chunks[0].s[4].data.push(0)),
            ..case("entry-bits-long", &d, tb(bits.clone(), &td), false)
        },
        // The repeat offset stays: the repeat after the entry copies from offset 32 (2.4).
        case(
            "entry-keeps-repeat",
            &d,
            TestBlock {
                delta: 1,
                ..tb(then(&[ent(0, full64), op(0, 100, 0)]), &td)
            },
            true,
        ),
        case(
            "entry-escapes",
            &d,
            tb(then(&[ent(200, full64), op(40, 100, 0), ent(288, 2)]), &td),
            true,
        ),
        // The last operations, near the end of the output, copy exactly.
        case("entry-tail", &d, tail_tb(tail.clone(), 45), true),
        DCase {
            change: resize(-10),
            ..case("entry-tail-past", &d, tail_tb(tail.clone(), 45), false)
        },
        DCase {
            change: resize(10),
            ..case("entry-tail-short", &d, tail_tb(tail.clone(), 45), false)
        },
        DCase {
            change: resize(-10),
            ..case(
                "entry-tail-literals-past",
                &d,
                tail_tb([&tail[..], &[op(20, 0, 0)]].concat(), 65),
                false,
            )
        },
        DCase {
            change: resize(-10),
            ..case(
                "entry-tail-match-past",
                &d,
                tail_tb([&tail[..], &[op(0, 20, 0)]].concat(), 45),
                false,
            )
        },
        // A match longer than 32 bytes needs an offset of at least 32 (SPEC_SIMD.md 4.3).
        case(
            "entry-long-match-offset",
            &d,
            tb(then(&[ent(1, 4), op(1, 40, 20)]), &td),
            false,
        ),
        // A chunk outputs at least as many bytes as it has operations, checked after it runs
        // (2.4, A.2).
        case(
            "entry-chunk-output",
            &d,
            TestBlock {
                chunk: 3,
                ..tb(then(&[ent(0, 1), ent(0, 1), ent(0, 1000)]), &td)
            },
            false,
        ),
        case(
            "entry-chunk-output-1",
            &d,
            TestBlock {
                chunk: 3,
                ..tb(then(&[ent(0, 1), ent(0, 2), ent(0, 1000)]), &td)
            },
            false,
        ),
        case(
            "entry-chunk-output-3",
            &d,
            TestBlock {
                chunk: 3,
                ..tb(then(&[ent(0, 1), ent(0, 4), ent(0, 1000)]), &td)
            },
            true,
        ),
        // Tokens range 0-199 (2.4, A.2), and entry tokens have bit 0 clear.
        case("token-198", &d, tb(then(&[ent(1, 1 << 15)]), &td), true),
        DCase {
            change: set_tok(3, 200),
            ..case("token-200", &d, tb(then(&[ent(1, 1 << 15)]), &td), false)
        },
        DCase {
            change: set_tok(3, 34 << 2 | 1),
            ..case("token-entry-bit-0", &d, tb(then(&[ent(0, 1)]), &td), false)
        },
        // A block's own token tables cover tokens 0-199 (2.4).
        case(
            "own-tokens-code",
            &d,
            TestBlock {
                modes: vec![CODE_LENS],
                ..tb(then(&[ent(0, 1 << 15)]), &td)
            },
            true,
        ),
        case(
            "own-tokens-class",
            &d,
            TestBlock {
                modes: vec![CLASS_LENS],
                ..tb(then(&[ent(0, 1 << 15)]), &td)
            },
            true,
        ),
        DCase {
            change: token_code(136),
            ..case("own-tokens-code-136", &d, tb(long.to_vec(), &td), true)
        },
        // An entry token with bit 0 set has no code (A.2).
        DCase {
            change: token_code(137),
            ..case("own-tokens-code-137", &d, tb(long.to_vec(), &td), false)
        },
        DCase {
            change: token_code(199),
            ..case("own-tokens-code-199", &d, tb(long.to_vec(), &td), false)
        },
        // Type 1 and 2 token tables are smaller.
        DCase {
            change: Some(Box::new(
                |b: &mut TestBuilder, e: &mut TestEnc, want: Vec<u8>| {
                    let mut lens = [0u8; 256];
                    for (v, l) in lens[..136].iter_mut().enumerate() {
                        *l = 7 + (v / 120) as u8;
                    }
                    recode(b, e, TOK, CODE_LENS, test_nibbles(&lens[..136]), &lens);
                    want
                },
            )),
            ..case(
                "own-tokens-type-2",
                &d,
                TestBlock {
                    modes: vec![CODE_LENS],
                    ..tb(long.to_vec(), &td)
                },
                false,
            )
        },
        // A type 4 block without entries, which could be type 2 (Appendix B).
        case(
            "no-entries",
            &d,
            TestBlock {
                modes: vec![4, CLASS_LENS, CURRENT],
                chunk: 1,
                ..tb(long.to_vec(), &td)
            },
            true,
        ),
    ];
    run_cases(cases, SIMD_PHRASE_BLOCK_TYPE as u64);
    // A dictionary without a phrase book has no type 4 blocks (2).
    let (plain, _) = test_simd_dict(&[], None, None, None);
    let (e, _) = test_pad(
        &mut TestBuilder::default(),
        &mut TestBlock {
            ops: long.to_vec(),
            lits: lits.clone(),
            typ: SIMD_PHRASE_BLOCK_TYPE as u64,
            ..Default::default()
        },
    );
    test_dict_corrupt("no phrase book", &plain, &e.bytes());
}

/// The header of blocks of type 2: the 64 bytes the block must save, with its header varint
/// (SPEC_DICT.md 2.2), and the flags.
#[test]
fn dict_decode_simd_header() {
    let mut b = TestBuilder::default();
    let content = b"0123456789".repeat(10);
    let (d, td) = test_simd_dict(&content, None, None, None);
    // Repeats of stored tokens output 31 bytes more than they take, so one of them sets how
    // many the block saves.
    let mut tb = TestBlock {
        ops: vec![op(0, 32, 100)],
        dict: Some(td),
        ..Default::default()
    };
    let (mut e, mut want) = b.build(&tb);
    loop {
        let saves = want.len() + 1 - e.bytes().len();
        if saves == MIN_SAVING {
            break;
        }
        if saves < MIN_SAVING {
            tb.ops.push(op(0, 32, 0));
        } else {
            tb.ops.last_mut().unwrap().ml -= (saves - MIN_SAVING).min(31);
        }
        (e, want) = b.build(&tb);
    }
    let block = e.bytes();
    test_dict_decode("64 bytes saved", &d, &block, &want);
    let mut got = Vec::new();
    d.decode(&mut got, &block).unwrap();
    assert!(got == want, "empty dst");
    // With a header varint of 5 bytes, the block saves 1 byte less.
    let (v, n) = get_uvarint(&block[1..]).unwrap();
    let mut long = vec![0];
    put_uvarint(&mut long, v);
    *long.last_mut().unwrap() |= 0x80;
    long.push(0);
    long.extend_from_slice(&block[1 + n..]);
    test_dict_corrupt("63 bytes saved", &d, &long);
    for f in [1 << 5, 1 << 6, 1 << 7, 7] {
        let mut bad = block.clone();
        bad[1 + n] |= f;
        test_dict_corrupt(&format!("flags {f:#x}"), &d, &bad);
    }
    // Hints are ignored.
    let mut hint = block.clone();
    hint[1 + n] |= 3 << 3;
    test_dict_decode("hints", &d, &hint, &want);
    test_dict_corrupt("no flags", &d, &block[..1 + n]);
}

/// Larger blocks only cost memory: every check is per chunk or per literal block.
const MAX_N: usize = 1 << 20;

/// Decodes body with d and a valid header of type 2, or 4 if typ is odd, and a decoded size of
/// `body.len()` plus the 64 bytes the format requires plus extra, in place and after the
/// content, on every tier (Go `FuzzDictDecodeSIMD`): with `Dict::decode`, and with
/// `decode_simd_dict_at` into a dst against a guard page, with the content and the phrase book
/// against guard pages too. All must agree, and keep the content.
fn fuzz_dict_decode_simd(d: &Dict, typ: u8, extra: u32, body: &[u8]) {
    let n = body.len() + 4 + MIN_SAVING + extra as usize;
    if body.is_empty() || n > MAX_N {
        return;
    }
    let mut src = vec![0];
    put_uvarint(
        &mut src,
        ((SIMD_DICT_BLOCK_TYPE + 2 * (typ & 1)) as u64) << 24 | n as u64,
    );
    src.extend_from_slice(body);
    let mut sg = Buffer::new(src.len()).unwrap();
    let src = guarded(&mut sg, &src);
    let cont = d.content().bytes();
    // Against the guard page after the content, reads past its padding fault, and against the
    // one before, reads before it.
    let mut da = DictAt::new(d, body.len() & 2 == 0, extra as u64);
    let (gc, gb) = da.get();
    let mut want: Option<Option<Vec<u8>>> = None;
    for in_place in [false, true] {
        let at = if in_place { 0 } else { cont.len() };
        // Against the guard page after dst, writes past it fault. Against the one before, writes
        // before the content do.
        let mut dg = Buffer::new(at + n).unwrap();
        let dst = dg.slice(at + n, body.len() & 1 == 0);
        let mut tier = 0;
        paired_tiers(|t, p| {
            let what = format!("{t:?} pivco {p:?}, in place {in_place}");
            tier += 1;
            let fill = 0xfe ^ extra as u8 ^ (tier as u8).wrapping_mul(0x35);
            dst[..at].copy_from_slice(&cont[..at]);
            dst[at..].fill(fill);
            FORCE_PLACE.set(Some(in_place));
            let mut out = vec![fill; 10];
            let got = d.decode(&mut out, src).map(|()| out);
            FORCE_PLACE.set(None);
            let direct = simd_header_of(&src[1..], true).and_then(|(size, ty, b)| {
                assert_eq!(size, n);
                let ph = ty == SIMD_PHRASE_BLOCK_TYPE;
                decode_simd_dict_at(dst, b, d, ph, in_place, true, gc, gb)
            });
            assert!(dst[..at] == cont[..at], "{what}: content changed");
            assert_eq!(got.is_ok(), direct.is_ok(), "{what}: {got:?} {direct:?}");
            let got = got.ok();
            let dec = d.decoder().decode(src).map(<[u8]>::to_vec).ok();
            assert!(dec == got, "{what}: DictDecoder differs");
            if let Some(o) = &got {
                assert!(
                    dst[at..] == o[..],
                    "{what}: decode_simd_dict output differs"
                );
                assert_eq!(direct, Ok(xxh3::hash(o)), "{what}: hash");
            }
            match &want {
                None => want = Some(got),
                Some(w) => assert!(*w == got, "{what}: differs from the first decode"),
            }
        });
    }
    test_dict_reference(d, src, want.flatten().as_deref());
}

/// Runs [`fuzz_dict_decode_simd`] on block, a block of d, and on mutants of it.
fn fuzz_with_mutants(rng: &mut Rng, d: &Dict, block: &[u8], mutants: usize) {
    let (size, typ, body) = simd_header_of(&block[1..], true).unwrap();
    let extra = (size - body.len() - 4 - MIN_SAVING) as u32;
    // The type bit is 1 for type 4.
    let typ = (typ == SIMD_PHRASE_BLOCK_TYPE) as u8;
    fuzz_dict_decode_simd(d, typ, extra, body);
    for _ in 0..mutants {
        let (typ, extra) = match rng.intn(8) {
            0 => (typ ^ 1, extra),
            1 => (typ, rng.intn(256) as u32),
            _ => (typ, extra),
        };
        fuzz_dict_decode_simd(d, typ, extra, &mutate(rng, body));
    }
}

/// The seeds of Go's `FuzzDictDecodeSIMD` that its test builder makes, and mutations of them.
/// Go also adds blocks of its dictionary encoders; the Go fixtures stand in for them
/// ([`dict_fixtures_mutated`]).
#[test]
#[cfg_attr(miri, ignore = "slow under Miri")]
fn fuzz_dict_decode_simd_seeded() {
    let mut rng = Rng(0xd1c7);
    let mut b = TestBuilder::default();
    let entries = test_dict_entries(&mut rng, 50);
    let mut seeds = Vec::new();
    for size in [0, 1, 32, 300, 4000] {
        let content = test_dict_content(&mut rng, size);
        let rep = (size / 2).checked_sub(1);
        let (d, td) = test_simd_dict(&content, rep, Some(&full_tables()), Some(&entries));
        for typ in [SIMD_DICT_BLOCK_TYPE, SIMD_PHRASE_BLOCK_TYPE] {
            let nops = 1 + rng.intn(300);
            let max_off = 1 << rng.intn(14);
            let (mut ops, lits) = test_ops(&mut rng, nops, ALPHABET, 288, max_off);
            if typ == SIMD_PHRASE_BLOCK_TYPE {
                for o in &mut ops {
                    if rng.intn(3) == 0 {
                        o.ent = 1 + rng.intn(entries.len() + 5);
                    }
                }
            }
            test_dict_fix_ops(&mut ops, size, td.rep, &entries);
            let chunk = (1 + rng.intn(100)).max(ops.len() / 100 + 1);
            let mut tb = TestBlock {
                ops,
                lits,
                chunk,
                lit_block: 1 + rng.intn(500),
                dict: Some(td.clone()),
                typ: typ as u64,
                modes: vec![4, CODE_LENS, 5, CURRENT, CLASS_LENS, 7],
                lit_modes: vec![5, CODE_LENS, DELTA_LENS, 7, CURRENT],
                delta: rng.uint64(),
                flat: rng.uint64(),
                ..Default::default()
            };
            let (e, _) = test_pad(&mut b, &mut tb);
            seeds.push((d.clone(), e.bytes()));
        }
    }
    // Blocks for the loops of chunks with entries and of blocks with the content in place, after
    // 300 bytes of content: a match that repeats the last 5 bytes of the content, an escaped
    // match with 7 bytes of it left, delta references with 10 bytes left, an escaped match at
    // offset 32 after its first 32 bytes copy as a pattern, and entries with escaped literals at
    // the end. Chunks of 3 operations run in the tail of batched loops.
    let content = test_dict_content(&mut rng, 300);
    let (cd, ctd) = test_simd_dict(&content, Some(250), None, Some(&entries));
    let cross = [
        op(0, 20, 5),
        op(10, 8, 25),
        op(3, 50, 48),
        op(0, 0, 101),
        op(20, 4, 0),
        op(40, 0, 32),
        op(0, 60, 0),
        ent(5, 8),
        op(3, 10, 77),
        op(2, 5, 13),
        ent(40, 3),
        ent(60, 8),
    ];
    for i in 0..16 {
        let (typ, ops) = if i & 1 != 0 {
            let ops = cross.iter().filter(|o| o.ent == 0).copied().collect();
            (SIMD_DICT_BLOCK_TYPE, ops)
        } else {
            (SIMD_PHRASE_BLOCK_TYPE, cross.to_vec())
        };
        let mut tb = TestBlock {
            ops,
            lits: test_dict_content(&mut rng, 300),
            chunk: [3, 100][i >> 1 & 1],
            dict: Some(ctd.clone()),
            typ: typ as u64,
            delta: (i >> 2 & 1) as u64 * u64::MAX,
            flat: (i >> 3) as u64 * u64::MAX,
            ..Default::default()
        };
        let (e, _) = test_pad(&mut b, &mut tb);
        seeds.push((cd.clone(), e.bytes()));
    }
    for (d, block) in &seeds {
        fuzz_with_mutants(&mut rng, d, block, 30);
    }
}

/// The blocks of types 2 and 4 of the Go fixtures (`tests/fixtures/dict.zip`), with their
/// dictionaries and outputs.
fn go_dict_blocks() -> Vec<(String, Dict, Vec<u8>, Vec<u8>)> {
    let files: HashMap<String, Vec<u8>> = crate::unzip::dict_fixtures().into_iter().collect();
    let manifest = std::str::from_utf8(&files["manifest.txt"]).unwrap();
    let mut dicts = HashMap::new();
    let mut out = Vec::new();
    for l in manifest.lines().filter(|l| l.starts_with("block ")) {
        let &[_, dict, input, level, _, file] = &l.split_whitespace().collect::<Vec<_>>()[..]
        else {
            panic!("block line {l:?}");
        };
        let block = &files[file];
        let (v, _) = get_uvarint(&block[1..]).unwrap();
        if ![SIMD_DICT_BLOCK_TYPE, SIMD_PHRASE_BLOCK_TYPE].contains(&((v >> 24) as u8)) {
            continue;
        }
        let d = dicts
            .entry(dict)
            .or_insert_with(|| Dict::parse(&files[&format!("dicts/{dict}.mzd")]).unwrap());
        let want = files[&format!("inputs/{input}")].clone();
        out.push((
            format!("{dict} {input} L{level}"),
            d.clone(),
            block.clone(),
            want,
        ));
    }
    assert!(out.len() > 300, "{} blocks", out.len());
    out
}

/// Every SIMD block of the Go fixtures decodes in place and after the content, on every tier,
/// against guard pages. The dictionaries S5-S7 have tables, and `phrases` has an empty content
/// with a phrase book.
#[test]
#[cfg_attr(miri, ignore = "Miri isolates the file system")]
fn dict_fixtures_decode() {
    let blocks = go_dict_blocks();
    paired_tiers(|tier, pv| {
        for (name, d, block, want) in &blocks {
            test_dict_decode(&format!("{name} {tier:?} {pv:?}"), d, block, want);
        }
    });
}

/// Mutations of the SIMD blocks of the Go fixtures decode alike in place and after the content,
/// on every tier.
#[test]
#[cfg_attr(miri, ignore = "Miri isolates the file system")]
fn dict_fixtures_mutated() {
    let mut rng = Rng(0xf1c5);
    for (_, d, block, _) in go_dict_blocks() {
        fuzz_with_mutants(&mut rng, &d, &block, 3);
    }
}
