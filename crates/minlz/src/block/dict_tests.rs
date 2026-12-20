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

//! Decoding MinLZ blocks of type 3 and 5 (`SPEC_DICT.md` 2.1, 2.5), ported from Go's
//! `TestDictDecodeMinLZ*` and `TestDictEmitT5` (`dict_test.go`) and `FuzzDictDecodeMinLZ`
//! (`fuzz_test.go`).
//!
//! [`decode_all`] decodes each block in both layouts, also with every buffer against guard pages,
//! and checks that they agree.

use std::collections::HashMap;

use super::decode::{Book, minlz_decode_after, minlz_decode_reloc};
use super::emit::{emit_copy, emit_copy_lits2, emit_copy_lits3, emit_literal};
use super::encode_phrase::{
    emit_copy_lits2_t5, emit_entry, emit_repeat_size_t5, emit_repeat_t5, entry_cost,
    phrase_copy_cost,
};
use super::format::{
    COPY2_LIT_MAX_LEN, MAX_COPY2_LITS, MAX_COPY2_OFFSET, MIN_COPY2_OFFSET, put_uvarint,
};
use super::*;
use crate::dict::{MINLZ_DICT_BLOCK_TYPE as T3, MINLZ_PHRASE_BLOCK_TYPE as T5, PAD, decode_ways};
use crate::guard::Buffer;
use crate::xxh3;

/// SplitMix64. Go's tests use math/rand; the exact values don't matter.
struct Rng(u64);

impl Rng {
    fn uint64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn intn(&mut self, n: usize) -> usize {
        (self.uint64() % n as u64) as usize
    }

    /// A number below one of `ns`, picked at random.
    fn below(&mut self, ns: &[usize]) -> usize {
        let n = ns[self.intn(ns.len())];
        self.intn(n)
    }

    /// `n` bytes from a small alphabet, so copies find matches. Go's `testDictContent`.
    fn content(&mut self, n: usize) -> Vec<u8> {
        const ALPHABET: &[u8] = b"aaabbcdef\x00\xff";
        (0..n)
            .map(|_| ALPHABET[self.intn(ALPHABET.len())])
            .collect()
    }
}

/// A dictionary of `content`, with the repeat position `rep` and a phrase book of `entries` if
/// given.
fn test_dict(content: &[u8], rep: Option<usize>, entries: Option<&[&[u8]]>) -> Dict {
    const FLAG_REPEAT: u8 = 1;
    const FLAG_PHRASES: u8 = 1 << 2;
    let mut flags = 0;
    let mut rest = Vec::new();
    if let Some(r) = rep {
        flags |= FLAG_REPEAT;
        put_uvarint(&mut rest, r as u64);
    }
    if let Some(es) = entries {
        flags |= FLAG_PHRASES;
        let mut b = (es.len() as u16).to_le_bytes().to_vec();
        b.extend(es.iter().map(|e| e.len() as u8));
        es.iter().for_each(|e| b.extend_from_slice(e));
        let mut blk = Vec::new();
        encode_uncompressed(&mut blk, &b);
        put_uvarint(&mut rest, blk.len() as u64);
        rest.extend(blk);
    }
    encode_uncompressed(&mut rest, content);
    let mut h = xxh3::Hasher::new();
    h.write(&[flags]);
    h.write(&rest);
    Dict::parse(&[&h.sum64().to_le_bytes()[..], &[flags], &rest].concat()).unwrap()
}

/// Builds a MinLZ block of type 3 or 5 op by op, and the output it decodes to. Go's
/// `testDictBlock`.
struct TestBlock<'a> {
    d: &'a Dict,
    b: Vec<u8>,
    /// The content, then the output.
    out: Vec<u8>,
    rep: usize,
}

impl<'a> TestBlock<'a> {
    fn new(d: &'a Dict) -> Self {
        TestBlock {
            d,
            b: Vec::new(),
            out: d.content().bytes().to_vec(),
            rep: d.repeat(),
        }
    }

    fn emit(&mut self, f: impl FnOnce(&mut [u8]) -> usize) {
        let mut tmp = [0; 1 << 10];
        let n = f(&mut tmp);
        self.b.extend_from_slice(&tmp[..n]);
    }

    fn lits(&mut self, s: &[u8]) {
        self.emit(|dst| emit_literal(dst, s));
        self.out.extend_from_slice(s);
    }

    /// Adds the output of a copy. Invalid blocks reach before the content; their output doesn't
    /// matter.
    fn copy_at(&mut self, offset: usize, length: usize) {
        if offset > self.out.len() {
            self.out.resize(self.out.len() + length, 0);
        } else {
            assert!(offset > 0);
            // In pieces of at most offset bytes, which all exist when they are copied: byte by
            // byte, every index retagged the whole output under Miri, which took over an hour
            // for minlz_dict_emit_t5.
            let mut left = length;
            while left > 0 {
                let n = left.min(offset);
                let from = self.out.len() - offset;
                self.out.extend_from_within(from..from + n);
                left -= n;
            }
        }
        self.rep = offset;
    }

    fn copy(&mut self, offset: usize, length: usize) {
        // Copies emit no repeats of 26-29 bytes: Copy1 continues with one of 256 or more.
        self.emit(|dst| emit_copy(dst, offset, length));
        self.copy_at(offset, length);
    }

    fn repeat(&mut self, length: usize) {
        self.emit(|dst| emit_repeat_t5(dst, length));
        self.copy_at(self.rep, length);
    }

    /// A copy with the literals `lits` fused to it: 1-4 for offsets up to `MAX_COPY2_OFFSET`,
    /// else 1-3.
    fn copy_lits(&mut self, lits: &[u8], offset: usize, length: usize) {
        self.emit(|dst| {
            if offset > MAX_COPY2_OFFSET {
                return emit_copy_lits3(dst, lits, offset, length);
            }
            if length <= COPY2_LIT_MAX_LEN {
                return emit_copy_lits2(dst, lits, offset, length);
            }
            let n = emit_copy_lits2(dst, lits, offset, COPY2_LIT_MAX_LEN);
            n + emit_repeat_t5(&mut dst[n..], length - COPY2_LIT_MAX_LEN)
        });
        self.out.extend_from_slice(lits);
        self.copy_at(offset, length);
    }

    /// An entry with length value `v` (25-28), with the literals `lits` before it for values 25
    /// and 27.
    fn entry(&mut self, v: u8, e: usize, lits: &[u8]) {
        self.b.push((v << 3) | 4);
        match v {
            25 => self.b.push((e | ((lits.len() - 1) << 6)) as u8),
            26 => self.b.push(e as u8),
            27 => self
                .b
                .extend_from_slice(&((e | ((lits.len() - 1) << 14)) as u16).to_le_bytes()),
            _ => self.b.extend_from_slice(&(e as u16).to_le_bytes()),
        }
        self.b.extend_from_slice(lits);
        self.out.extend_from_slice(lits);
        let p = self.d.phrases().unwrap();
        self.out.extend_from_slice(p.entry(e as u16));
    }

    /// Adds `n` operations chosen by `rng`, of every kind the decoders tell apart: literals,
    /// copies in the block, into the content, from its first byte and from the content into the
    /// block, plain and with fused literals, overlapping or not, repeats and, with a phrase
    /// book, entries of every form, also of numbers from the count up. Go's `randOps`.
    fn rand_ops(&mut self, rng: &mut Rng, n: usize) {
        let cl = self.d.content_size();
        for _ in 0..n {
            let pos = self.out.len();
            let l = 4 + rng.below(&[13, 61, 300]);
            match rng.intn(10) {
                k if k < 2 || pos == 0 => {
                    let n = 1 + rng.below(&[4, 40, 100]);
                    self.lits(&rng.content(n));
                }
                k if k < 6 => {
                    // The first byte of the content, anywhere, close, or up to 81 bytes before
                    // the block.
                    let off = match rng.intn(4) {
                        0 => pos,
                        1 => 1 + rng.intn(pos),
                        2 => 1 + rng.intn(pos.min(64)),
                        _ => (pos - cl + 1 + rng.intn(cl.min(80) + 1)).min(pos),
                    };
                    let n = 1 + rng.intn(3);
                    let lits = rng.content(n);
                    if off >= MIN_COPY2_OFFSET && rng.intn(2) == 0 {
                        self.copy_lits(&lits, off, l);
                    } else {
                        self.copy(off, l);
                    }
                }
                k if k < 8 => self.repeat(1 + rng.below(&[25, 300])),
                _ => match self.d.phrases() {
                    None => self.lits(&rng.content(1)),
                    Some(p) => {
                        let v = 25 + rng.intn(4);
                        let e = match rng.intn(6) {
                            0 => rng.intn(p.count() + 1),
                            1 => rng.uint64() as usize,
                            k => [63, 255, (1 << 14) - 1, 65535][k - 2],
                        } % [64, 256, 1 << 14, 1 << 16][v - 25];
                        let lits = match v & 1 {
                            1 => {
                                let n = 1 + rng.intn(4);
                                rng.content(n)
                            }
                            _ => Vec::new(),
                        };
                        self.entry(v as u8, e, &lits);
                    }
                },
            }
        }
    }

    /// The block with its indicator byte and a header of type `typ`.
    fn block(&self, typ: u8) -> Vec<u8> {
        let mut b = vec![0];
        let size = self.out.len() - self.d.content_size();
        put_uvarint(&mut b, ((typ as u64) << 24) | size as u64);
        b.extend_from_slice(&self.b);
        b
    }

    fn want(&self) -> Vec<u8> {
        self.out[self.d.content_size()..].to_vec()
    }
}

/// A buffer against guard pages that grows on demand.
struct Guard {
    buf: Buffer,
    cap: usize,
}

impl Guard {
    fn new() -> Guard {
        Guard {
            buf: Buffer::new(0).unwrap(),
            cap: 0,
        }
    }

    fn slice(&mut self, n: usize, at_end: bool) -> &mut [u8] {
        if n > self.cap {
            self.cap = n.next_power_of_two();
            self.buf = Buffer::new(self.cap).unwrap();
        }
        self.buf.slice(n, at_end)
    }
}

/// Guard buffers for [`decode_guarded`]: reads past the input, the content and the phrase book
/// with their padding fault, and so do writes past the output; or, against the page before,
/// reads before the content and writes before the output.
struct Guards {
    src: Guard,
    dst: Guard,
    cont: Guard,
    book: Guard,
}

impl Guards {
    fn new() -> Guards {
        Guards {
            src: Guard::new(),
            dst: Guard::new(),
            cont: Guard::new(),
            book: Guard::new(),
        }
    }
}

/// Decodes `blk`, a block of type 3 or 5 of `d`, with the decoder's entry point of a layout, on
/// copies of its input, content and phrase book against guard pages: after them, or with
/// `before`, the output and the content after the page before them.
fn decode_guarded(
    g: &mut Guards,
    d: &Dict,
    blk: &DictBlock<'_>,
    reloc: bool,
    before: bool,
) -> Result<Vec<u8>, Error> {
    let (cl, size) = (d.content_size(), blk.size);
    let src = g.src.slice(blk.body.len(), true);
    src.copy_from_slice(blk.body);
    let src = &*src;
    let book = (blk.typ == T5).then(|| {
        let p = d.phrases().unwrap();
        let b = g.book.slice(p.book().len(), true);
        b.copy_from_slice(p.book());
        Book {
            buf: b,
            dir: p.dir(),
        }
    });
    let n = if reloc { size } else { cl + size };
    let dst = g.dst.slice(n, !before);
    // Output must not depend on what dst held before.
    dst.fill(0xfe);
    let res = if reloc {
        let cont = g.cont.slice(cl + PAD, !before);
        cont.copy_from_slice(d.content().padded());
        // SAFETY: dst holds the output, apart from cont and the book, whose directory is the
        // dictionary's, for a copy of its book.
        unsafe { minlz_decode_reloc(dst.as_mut_ptr(), size, src, d.repeat(), cont, book) }
    } else {
        dst[..cl].copy_from_slice(d.content().bytes());
        // SAFETY: dst holds the content and the output, apart from the book, whose directory is
        // the dictionary's, for a copy of its book.
        let r = unsafe { minlz_decode_after(dst.as_mut_ptr(), cl, n, src, d.repeat(), book) };
        assert!(
            dst[..cl] == *d.content().bytes(),
            "decoding changed the content"
        );
        r
    };
    res.map(|()| dst[n - size..].to_vec())
}

/// Decodes `block` with `d` every way of [`decode_ways`] and, for blocks of type 3 and 5, after
/// the content in a `Vec` with other bytes in front of it, and with [`decode_guarded`] in both
/// layouts. All must agree, and the result is their output or error.
///
/// A block larger than its decoded size, which `Dict::decode` rejects first, must only decode
/// alike in [`decode_guarded`].
fn decode_all(g: &mut Guards, d: &Dict, block: &[u8]) -> Result<Vec<u8>, Error> {
    let got = decode_ways(d, block);
    let want = reference_decode(d, block);
    assert_eq!(
        got.as_ref().ok(),
        want.as_ref().ok(),
        "reference: {:?} vs {:?}",
        got.as_ref().err(),
        want.as_ref().err()
    );
    let Ok(Some(blk)) = d.block_header(block) else {
        return got;
    };
    if blk.typ != T3 && blk.typ != T5 {
        return got;
    }
    // A copy that reaches before the content must fail, also when dst has bytes there.
    let cl = d.content_size();
    let mut buf = vec![0xa5; 7];
    buf.extend_from_slice(d.content().bytes());
    let res = decode_dict_into(&mut buf, 7 + cl, d, &blk);
    assert!(buf[7..7 + cl] == *d.content().bytes());
    let after = res.map(|()| buf[7 + cl..].to_vec());
    assert_eq!(after, got, "after the content");
    if after.is_err() {
        assert_eq!(buf.len(), 7 + cl, "after the content: dst grew on error");
    }
    // To a slice of the decoded size, as streams decode into the caller's buffer.
    let mut out = vec![0xa5; blk.size];
    let to = decode_dict_to(&mut out, d, &blk).map(|()| out);
    assert_eq!(to, got, "to a slice");

    let first = decode_guarded(g, d, &blk, false, false);
    for (reloc, before) in [(false, true), (true, false), (true, true)] {
        assert_eq!(
            decode_guarded(g, d, &blk, reloc, before),
            first,
            "relocating {reloc}, before {before}"
        );
    }
    if blk.body.len() <= blk.size {
        assert_eq!(first, got, "entry points");
    }
    got
}

/// Decodes `block` with the reference decoder and `d` parsed by the reference.
pub(super) fn reference_decode(d: &Dict, block: &[u8]) -> Result<Vec<u8>, String> {
    use crate::reference::{RefDict, decode_block_dict, parse_dict};
    thread_local! {
        static DICTS: std::cell::RefCell<Vec<(u64, std::rc::Rc<RefDict>)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let rd = DICTS.with_borrow_mut(|ds| {
        if let Some((_, r)) = ds.iter().find(|(id, _)| *id == d.id()) {
            return r.clone();
        }
        let r = std::rc::Rc::new(
            parse_dict(d.as_bytes()).expect("the reference parses the dictionary"),
        );
        ds.push((d.id(), r.clone()));
        r
    });
    decode_block_dict(block, Some(&rd))
}

/// `decode_all` must give `want`.
fn check(g: &mut Guards, name: &str, d: &Dict, block: &[u8], want: &[u8]) {
    match decode_all(g, d, block) {
        Ok(got) => assert!(got == want, "{name}: output differs"),
        Err(e) => panic!("{name}: {e}"),
    }
}

/// `decode_all` must report a corrupt block.
fn corrupt(g: &mut Guards, name: &str, d: &Dict, block: &[u8]) {
    let r = decode_all(g, d, block);
    assert!(matches!(r, Err(Error::Corrupt(_))), "{name}: {r:?}");
}

/// Go's `TestDictDecodeMinLZOps`, with offset = position + 1 for empty content added.
#[test]
fn minlz_dict_ops() {
    let mut g = Guards::new();
    let content = b"0123456789abcdefghijklmnopqrstuvwxyz, the content of the dictionary";
    let cl = content.len();
    let z64 = [b'z'; 64];
    let entries: &[&[u8]] = &[b"first", b"", b"third entry", &z64];
    let d = test_dict(content, Some(cl - 3), Some(entries));
    let no_book = Dict::from_content(content, None).unwrap();

    let mut b = TestBlock::new(&d);
    b.repeat(8); // From the repeat position, 3 bytes before the end of the content, into its own output.
    b.lits(b"abc");
    b.copy(5, 10); // Crosses from the content into the block.
    b.copy(b.out.len(), 4); // From the first byte of the content.
    let want = b.want();
    check(&mut g, "repeat, crossing copies", &d, &b.block(T3), &want);
    check(&mut g, "type 5 without entries", &d, &b.block(T5), &want);

    let mut b = TestBlock::new(&no_book);
    b.lits(b"x");
    b.copy(cl + 1, 6);
    check(
        &mut g,
        "offset at the content start",
        &no_book,
        &b.block(T3),
        &b.want(),
    );
    corrupt(&mut g, "type 5 without phrase book", &no_book, &b.block(T5));
    let mut bad = TestBlock::new(&no_book);
    bad.lits(b"x");
    bad.copy(cl + 2, 6);
    corrupt(
        &mut g,
        "offset before the content",
        &no_book,
        &bad.block(T3),
    );
    let mut bad = TestBlock::new(&no_book);
    bad.copy(cl + 1, 6);
    corrupt(
        &mut g,
        "offset before the content, first op",
        &no_book,
        &bad.block(T3),
    );

    let mut b = TestBlock::new(&d);
    b.lits(b"start ");
    for v in 25..=28 {
        let odd = v & 1 == 1;
        if odd {
            for n in 1..=4 {
                b.entry(v, 0, &b"abcd"[..n]);
                b.entry(v, 2, &b"efgh"[..n]);
            }
        }
        b.entry(v, 3, &b"ij"[..if odd { 2 } else { 0 }]);
        b.entry(v, 1, &b"k"[..if odd { 1 } else { 0 }]);
    }
    b.entry(26, 200, b""); // Past the count: copies nothing.
    b.entry(28, 65535, b""); // Likewise.
    b.copy(7, 9);
    b.repeat(30); // Values 29-31 stay repeats in type 5.
    check(&mut g, "entries", &d, &b.block(T5), &b.want());

    // Fused literals before an empty entry, at the end of the output with ops left in the fast
    // loop.
    let mut b = TestBlock::new(&d);
    b.lits(b"0123456789");
    b.copy(10, 200); // A block may not be larger than its output.
    b.entry(25, 1, b"xy");
    for _ in 0..6 {
        b.entry(28, 60000, b"");
    }
    check(
        &mut g,
        "fused literals at the end",
        &d,
        &b.block(T5),
        &b.want(),
    );
    let mut b = TestBlock::new(&d);
    b.lits(b"0123456789");
    b.copy(10, 100);
    b.entry(27, 1, b"xyz");
    check(
        &mut g,
        "fused literals at the end, tail loop",
        &d,
        &b.block(T5),
        &b.want(),
    );

    // In type 3, values 25-28 are repeats of 26-29 bytes.
    let mut b = TestBlock::new(&no_book);
    b.lits(b"abcdefgh");
    b.copy(8, 8);
    b.b.push((27 << 3) | 4);
    b.copy_at(8, 28);
    check(&mut g, "type 3 value 27", &no_book, &b.block(T3), &b.want());

    // Truncated and oversized entries.
    let mut b = TestBlock::new(&d);
    b.lits(b"abc");
    b.entry(27, 2, b"de");
    let blk = b.block(T5);
    let n = blk.len();
    corrupt(&mut g, "truncated entry number", &d, &blk[..n - 3]);
    let missing = [&blk[..n - 2], &blk[n - 1..]].concat();
    corrupt(&mut g, "missing literal", &d, &missing);
    let mut short = vec![0];
    put_uvarint(&mut short, (5 << 24) | (b.out.len() - cl - 1) as u64);
    let (_, h) = format::get_uvarint(&blk[1..]).unwrap();
    short.extend_from_slice(&blk[1 + h..]);
    corrupt(&mut g, "entry past the end", &d, &short);
}

/// Go's `TestDictDecodeMinLZCross`: copies of 1-70 and 300 bytes that start k bytes before the
/// block, so most continue into it, as types 3 and 5, after 0 or 5 literals, and before nothing
/// or 10 copies, which keep them in the fast loop. k 1 and 3 repeat short runs, k the content
/// size copies from its first byte, and k one more is before it.
#[test]
fn minlz_dict_cross() {
    let mut g = Guards::new();
    let content = Rng(1).content(100);
    let cl = content.len();
    // decode_ways decodes each block three times more than Dict::decode did, so Miri takes
    // fewer lengths and copies after the first.
    let mut lengths: Vec<usize> = if cfg!(miri) {
        vec![1, 4, 16, 17, 40]
    } else {
        (1..=70).collect()
    };
    lengths.push(300);
    let ks: &[usize] = if cfg!(miri) {
        &[1, 16, 17, 100, 101]
    } else {
        &[1, 2, 3, 4, 15, 16, 17, 63, 64, 65, 100, 101]
    };
    for &k in ks {
        // Repeats of 1-3 bytes start at the repeat offset, k unless it is past the content.
        let d = test_dict(&content, cl.checked_sub(k), Some(&[b"entry"]));
        for pre in [0, 5] {
            for post in [0, if cfg!(miri) { 4 } else { 10 }] {
                for &l in &lengths {
                    let mut b = TestBlock::new(&d);
                    if pre > 0 {
                        b.lits(&content[..pre]);
                    }
                    let mut valid = true;
                    if l < 4 {
                        b.repeat(l);
                    } else {
                        b.copy(pre + k, l);
                        valid = k <= cl;
                    }
                    for _ in 0..post {
                        b.copy(50, 8);
                    }
                    if b.b.len() > b.out.len() - cl {
                        continue; // Larger than its output.
                    }
                    for typ in [T3, T5] {
                        let name = format!("k {k} pre {pre} post {post} length {l} type {typ}");
                        let blk = b.block(typ);
                        if valid {
                            check(&mut g, &name, &d, &blk, &b.want());
                        } else {
                            corrupt(&mut g, &name, &d, &blk);
                        }
                    }
                }
            }
        }
    }
}

/// Go's `TestDictDecodeMinLZEntryEnd`: entries of every value, of 0-64 bytes and past the count,
/// after 0-4 fused literals and before 0-70 literals, so they end in the last 70 bytes of the
/// output, where entries copy exactly. Empty entries after them end some blocks, with input left
/// in the fast loop. A copy from the first byte of the content comes first, so the blocks are not
/// larger than their output.
#[test]
fn minlz_dict_entry_end() {
    let mut g = Guards::new();
    let mut rng = Rng(1);
    let entries: Vec<Vec<u8>> = [0, 1, 2, 3, 4, 5, 15, 16, 17, 63, 64]
        .iter()
        .map(|&n| rng.content(n))
        .collect();
    let refs: Vec<&[u8]> = entries.iter().map(|e| &e[..]).collect();
    let content = rng.content(300);
    let d = test_dict(&content, Some(10), Some(&refs));
    let lits = rng.content(70);
    let (posts, empties): (&[usize], &[usize]) = if cfg!(miri) {
        (&[0, 4, 64], &[0, 1])
    } else {
        (&[0, 1, 3, 4, 5, 16, 19, 20, 21, 40, 63, 64, 70], &[0, 1, 7])
    };
    for e in 0..=entries.len() {
        // Entries of 0, 4 and 64 bytes, and a number from the count up: decode_ways decodes each
        // block three times more than Dict::decode did.
        if cfg!(miri) && ![0, 4, 10, 11].contains(&e) {
            continue;
        }
        for v in 25..=28u8 {
            for ll in 0..5 {
                if (v & 1 == 1) != (ll > 0) {
                    continue;
                }
                for &post in posts {
                    for &empty in empties {
                        let mut b = TestBlock::new(&d);
                        b.copy(content.len(), 100);
                        b.entry(v, e, &lits[..ll]);
                        if post > 0 {
                            b.lits(&lits[..post]);
                        }
                        for _ in 0..empty {
                            b.entry(28, 65535, b"");
                        }
                        let name = format!("entry {e} value {v} literals {ll} post {post}");
                        check(&mut g, &name, &d, &b.block(T5), &b.want());
                    }
                }
            }
        }
    }
}

/// Go's `TestDictDecodeMinLZRandom`: blocks of random operations of every kind, with content of
/// several sizes, as type 5 and as type 3, where entries are repeats and the rest of the block
/// is whatever follows, so the decoders need only agree.
#[test]
fn minlz_dict_random() {
    let mut g = Guards::new();
    let mut rng = Rng(1);
    let (n, sizes): (usize, &[usize]) = if cfg!(miri) {
        (4, &[0, 1, 16, 100])
    } else {
        (300, &[0, 1, 3, 16, 100, 1000, 70000])
    };
    for &cl in sizes {
        let entries: Vec<Vec<u8>> = (0..300)
            .map(|_| {
                let n = rng.intn(65);
                rng.content(n)
            })
            .collect();
        let refs: Vec<&[u8]> = entries.iter().map(|e| &e[..]).collect();
        let content = rng.content(cl);
        let d = test_dict(&content, (cl / 2).checked_sub(1), Some(&refs));
        for i in 0..n {
            let mut b = TestBlock::new(&d);
            let ops = 1 + rng.intn(40);
            b.rand_ops(&mut rng, ops);
            let size = b.out.len() - cl;
            let name = format!("content {cl} block {i}");
            if size > 0 && b.b.len() <= size {
                check(&mut g, &name, &d, &b.block(T5), &b.want());
            } else {
                corrupt(&mut g, &name, &d, &b.block(T5));
            }
            let _ = decode_all(&mut g, &d, &b.block(T3));
        }
    }
}

/// A dictionary with a phrase book and no content: entries may start at position 0, which
/// copies and repeats may not reach before.
#[test]
fn minlz_dict_empty_content() {
    let mut g = Guards::new();
    let d = test_dict(b"", None, Some(&[b"hello", b"", b" world"]));
    let mut b = TestBlock::new(&d);
    b.entry(26, 1, b""); // Empty, at position 0.
    b.entry(26, 0, b"");
    b.entry(25, 2, b"!");
    b.copy(12, 12); // From position 0.
    b.repeat(5);
    b.entry(28, 3, b""); // Past the count.
    check(&mut g, "entries first", &d, &b.block(T5), &b.want());

    let mut bad = TestBlock::new(&d);
    bad.entry(26, 0, b"");
    bad.copy(6, 4);
    corrupt(&mut g, "copy before position 0", &d, &bad.block(T5));
    let mut bad = TestBlock::new(&d);
    bad.repeat(4); // The repeat offset starts at 1.
    corrupt(&mut g, "repeat at position 0", &d, &bad.block(T3));
    let mut bad = TestBlock::new(&d);
    for _ in 0..3 {
        bad.entry(28, 1, b"");
    }
    corrupt(&mut g, "no output", &d, &bad.block(T5));
}

/// TestDictEmitT5: the emitters of blocks of type 5 decode with every decoder, and write the
/// sizes that the encoders count.
#[test]
fn minlz_dict_emit_t5() {
    let mut g = Guards::new();
    let mut rng = Rng(1);
    // No copy reaches into the content, so Miri, which takes 40 s to make and parse one of 70000
    // bytes, gets a small one.
    let content = rng.content(if cfg!(miri) { 2000 } else { 70000 });
    // Go's testDictEntries: every length, and the longest.
    let ents: Vec<Vec<u8>> = (0..300)
        .map(|i| {
            let l = [0, 1, 2, 31, 32, 33, 63, 64, 0, 7]
                .get(i)
                .copied()
                .unwrap_or_else(|| rng.intn(65));
            rng.content(l)
        })
        .collect();
    let refs: Vec<&[u8]> = ents.iter().map(Vec::as_slice).collect();
    let d = test_dict(&content, None, Some(&refs));
    let p = d.phrases().unwrap();
    let mut b = TestBlock::new(&d);
    let lits = b"0123456";
    for e in [0, 63, 64, 255, 256, 299, 300, (1 << 14) - 1, 1 << 14, 65534] {
        for ll in 0..lits.len() {
            b.emit(|dst| {
                let n = emit_entry(dst, &lits[..ll], e);
                assert_eq!(n, entry_cost(ll, e) + ll, "entry {e} after {ll} literals");
                n
            });
            b.out.extend_from_slice(&lits[..ll]);
            b.out.extend_from_slice(p.entry(e as u16));
        }
    }
    b.copy(1000, 4);
    // Miri gets the lengths at the bounds of the encodings, of repeats and of the repeats that
    // continue copies, and no offset that needs 64 KiB of output before it: the whole test took
    // it over an hour.
    let repeats: Vec<usize> = if cfg!(miri) {
        vec![1, 2, 25, 26, 27, 28, 29, 30, 31, 285, 286, 300]
    } else {
        (1..=300).collect()
    };
    for l in repeats {
        b.emit(|dst| {
            let n = emit_repeat_t5(dst, l);
            assert_eq!(n, emit_repeat_size_t5(l), "repeat of {l} bytes");
            n
        });
        b.copy_at(b.rep, l);
    }
    let (offsets, lengths): (&[usize], Vec<usize>) = if cfg!(miri) {
        let ls = vec![4, 5, 11, 12, 13, 36, 37, 38, 39, 40, 41, 296, 297, 299];
        (&[MIN_COPY2_OFFSET, 1000], ls)
    } else {
        let ls = std::iter::successors(Some(4), |l| Some(l + 1 + l / 40)).take_while(|&l| l < 300);
        (&[MIN_COPY2_OFFSET, 1000, MAX_COPY2_OFFSET], ls.collect())
    };
    for &off in offsets {
        for &l in &lengths {
            for ll in 1..=MAX_COPY2_LITS {
                b.emit(|dst| {
                    let n = emit_copy_lits2_t5(dst, &lits[..ll], off, l);
                    let cost = phrase_copy_cost(ll, off, l) + ll;
                    assert_eq!(n, cost, "copy of {l} bytes at {off} after {ll} literals");
                    n
                });
                b.out.extend_from_slice(&lits[..ll]);
                b.copy_at(off, l);
            }
        }
    }
    check(&mut g, "emitters", &d, &b.block(T5), &b.want());
}

/// In type 5, a repeat of 26-29 bytes is written as two repeats, which continue the same copy,
/// and decodes as in type 3. As one, its length value is an entry in type 5.
#[test]
fn minlz_dict_repeat_26_to_29() {
    let mut g = Guards::new();
    let content = b"the content, with a repeat position";
    let d = test_dict(content, Some(4), Some(&[b"entry zero"]));
    for length in 24..=31 {
        let mut b = TestBlock::new(&d);
        b.lits(b"0123456789");
        b.copy(10, 10);
        b.repeat(length);
        b.lits(b"end");
        let want = b.want();
        check(
            &mut g,
            &format!("{length}, type 3"),
            &d,
            &b.block(T3),
            &want,
        );
        check(
            &mut g,
            &format!("{length}, type 5"),
            &d,
            &b.block(T5),
            &want,
        );
    }
    // One repeat of 27 bytes. In type 5 its length value is entry 26, whose number is the
    // literal tag after it, 0, and the literal is then a truncated Copy2.
    let mut b = TestBlock::new(&d);
    b.lits(b"abcd");
    b.b.push((26 << 3) | 4);
    b.copy_at(b.rep, 27);
    b.lits(b"z");
    check(&mut g, "one repeat, type 3", &d, &b.block(T3), &b.want());
    corrupt(&mut g, "one repeat, type 5", &d, &b.block(T5));
}

/// [`Dict::append_decoded`] keeps what `dst` holds, also on error, and
/// `decode_dict_into` copies from the content in front of the output.
#[test]
fn minlz_dict_append() {
    let content = b"some content to copy from";
    let d = test_dict(content, None, Some(&[b"entry"]));
    let mut b = TestBlock::new(&d);
    b.lits(b"x");
    b.copy(content.len() + 1, 7);
    b.entry(26, 0, b"");
    let blk = b.block(T5);
    let mut dst = b"prefix".to_vec();
    d.append_decoded(&mut dst, &blk).unwrap();
    assert_eq!(dst, [&b"prefix"[..], &b.want()].concat());
    let n = dst.len();
    assert!(d.append_decoded(&mut dst, &blk[..blk.len() - 1]).is_err());
    assert_eq!(dst.len(), n);

    let mut dst = [&b"prefix"[..], content].concat();
    let blk = d.block_header(&blk).unwrap().unwrap();
    decode_dict_into(&mut dst, 6 + content.len(), &d, &blk).unwrap();
    assert_eq!(dst, [&b"prefix"[..], content, &b.want()].concat());
}

/// The dictionaries and the blocks of type 3 and 5 of `tests/fixtures/dict.zip`, written by
/// Go's encoders, with the inputs they decode to.
fn go_blocks() -> Vec<(String, Dict, Vec<u8>, Vec<u8>)> {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dict.zip");
    let z = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    let files: HashMap<String, Vec<u8>> = crate::unzip::unzip(&z).into_iter().collect();
    let manifest = std::str::from_utf8(&files["manifest.txt"]).unwrap();
    let mut dicts: HashMap<&str, Dict> = HashMap::new();
    let mut out = Vec::new();
    for line in manifest.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let &["block", dict, input, level, _, file] = &f[..] else {
            continue;
        };
        let d = dicts
            .entry(dict)
            .or_insert_with(|| Dict::parse(&files[&format!("dicts/{dict}.mzd")]).unwrap())
            .clone();
        let block = &files[file];
        match d.block_header(block) {
            Ok(Some(b)) if b.typ == T3 || b.typ == T5 => {}
            _ => continue,
        }
        let want = files[&format!("inputs/{input}")].clone();
        out.push((format!("{dict} {input} L{level}"), d, block.clone(), want));
    }
    out
}

/// Every block of type 3 and 5 of the Go fixtures decodes alike in both layouts.
#[test]
#[cfg_attr(miri, ignore = "reads files")]
fn minlz_dict_go_blocks() {
    let mut g = Guards::new();
    let blocks = go_blocks();
    let mut t5 = 0;
    for (name, d, block, want) in &blocks {
        check(&mut g, name, d, block, want);
        t5 += (d.block_header(block).unwrap().unwrap().typ == T5) as usize;
    }
    eprintln!("{} blocks, {t5} of type 5", blocks.len());
    assert!(blocks.len() >= 150 && t5 >= 30);
}

/// Applies 1 to 4 random edits: bit flips, byte overwrites, cuts and short appends.
fn mutate(rng: &mut Rng, b: &[u8]) -> Vec<u8> {
    let mut d = b.to_vec();
    for _ in 0..1 + rng.intn(4) {
        if d.is_empty() {
            d.push(rng.uint64() as u8);
            continue;
        }
        let i = rng.intn(d.len());
        match rng.intn(4) {
            0 => d[i] ^= 1 << rng.intn(8),
            1 => d[i] = rng.uint64() as u8,
            2 => d.truncate(i),
            _ => d.extend((0..1 + rng.intn(8)).map(|_| rng.uint64() as u8)),
        }
    }
    d
}

/// Go's `FuzzDictDecodeMinLZ` over seeds and seeded mutations of them: each mutant decodes in
/// both layouts, with guard pages, with the dictionary of its seed or another one. The body is
/// mutated, and sometimes the decoded size and the type.
fn fuzz_dict_decode_minlz(seeds: &[(Dict, Vec<u8>)], dicts: &[Dict], mutants: usize) {
    let mut g = Guards::new();
    let mut rng = Rng(0x5eed);
    for (d, block) in seeds {
        let _ = decode_all(&mut g, d, block);
        let blk = d.block_header(block).unwrap().unwrap();
        for _ in 0..mutants {
            let body = mutate(&mut rng, blk.body);
            let size = match rng.intn(4) {
                0 => body.len() + rng.intn(300),
                1 => (blk.size + rng.intn(5)).saturating_sub(2),
                _ => blk.size,
            };
            let typ = match rng.intn(8) {
                0 => T3 + T5 - blk.typ,
                _ => blk.typ,
            };
            let mut b = vec![0];
            put_uvarint(&mut b, ((typ as u64) << 24) | size as u64);
            b.extend_from_slice(&body);
            let d = match rng.intn(4) {
                0 => &dicts[rng.intn(dicts.len())],
                _ => d,
            };
            let _ = decode_all(&mut g, d, &b);
        }
    }
}

/// The dictionaries of Go's `FuzzDictDecodeMinLZ`, with a phrase book and contents of several
/// sizes, and blocks of random operations with them.
fn fuzz_seeds(blocks: usize) -> (Vec<Dict>, Vec<(Dict, Vec<u8>)>) {
    let content = b"Dictionary content with some words: alpha beta gamma delta. ".repeat(20);
    let z64 = [b'z'; 64];
    let entries: &[&[u8]] = &[b"alpha", b"", b"gamma delta", &z64];
    let mut rng = Rng(1);
    let records = rng.content(70000);
    let contents: [&[u8]; 5] = [&content, &[], &content[..1], &content[..16], &records];
    let dicts: Vec<Dict> = contents
        .iter()
        .map(|c| test_dict(c, c.len().checked_sub(1).map(|r| r.min(7)), Some(entries)))
        .collect();
    let mut seeds = Vec::new();
    for d in &dicts {
        for _ in 0..blocks {
            let mut b = TestBlock::new(d);
            b.rand_ops(&mut rng, 20);
            seeds.push((d.clone(), b.block(T5)));
        }
    }
    let mut b = TestBlock::new(&dicts[0]);
    b.lits(b"abc");
    for v in 25..=28 {
        b.entry(
            v,
            (v - 25) as usize,
            &b"xy"[..if v & 1 == 1 { 2 } else { 0 }],
        );
    }
    b.copy(70, 200);
    b.repeat(3);
    seeds.push((dicts[0].clone(), b.block(T5)));
    (dicts, seeds)
}

#[test]
fn fuzz_dict_decode_minlz_built() {
    let (dicts, seeds) = fuzz_seeds(if cfg!(miri) { 1 } else { 4 });
    fuzz_dict_decode_minlz(&seeds, &dicts, if cfg!(miri) { 3 } else { 200 });
}

#[test]
#[cfg_attr(miri, ignore = "reads files")]
fn fuzz_dict_decode_minlz_go_blocks() {
    let (mut dicts, _) = fuzz_seeds(0);
    let seeds: Vec<(Dict, Vec<u8>)> = go_blocks()
        .into_iter()
        .map(|(_, d, block, _)| (d, block))
        .collect();
    dicts.extend(seeds.iter().map(|s| s.0.clone()));
    fuzz_dict_decode_minlz(&seeds, &dicts, 30);
}
