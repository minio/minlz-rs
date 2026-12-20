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

//! Tests of dictionaries and the blocks that use them, ported from Go's
//! `internal/reference/dict_test.go`. A port of its builder makes blocks of types 2 and 4: it runs
//! their operations as the specs say, and codes their streams with the pivco encoder of the main
//! implementation. The cases cite the rules of SPEC_DICT.md they test.

use super::dict::{MAX_COMMENT, MAX_DICT_CONTENT, MAX_PHRASE_BOOK, TABLE_STREAMS};
use super::simd::{
    DELTA_CLASSES, ENTRY_TOKEN_GROUPS, MAX_ENTRY_TOKEN, MODE_CLASS_LENGTHS, MODE_CODE_LENGTHS,
    MODE_CURRENT, MODE_DELTA_LENGTHS, SIMD_STREAMS, STREAM_ESCAPES, STREAM_LIT_LENS,
    STREAM_LITERALS, STREAM_OFFSET_BITS, STREAM_OFFSETS, STREAM_TOKENS, in_class_lengths,
};
use super::{
    DictWalker, MAX_BLOCK_SIZE, RefDict, SimdWalker, decode_block, decode_block_dict, parse_dict,
    uvarint, walk_block_dict,
};
use crate::Level;
use crate::pivco::{Encoder, Table, build_lengths};

/// Go's upstream xorshift, for random inputs.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn intn(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn put_uvarint(b: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        b.push(v as u8 | 0x80);
        v >>= 7;
    }
    b.push(v as u8);
}

fn uv(v: u64) -> Vec<u8> {
    let mut b = Vec::new();
    put_uvarint(&mut b, v);
    b
}

/// Returns the dictionary whose bytes after the ID are `parts`, with the ID of SPEC_DICT.md 1.1:
/// the hash of the flags without bit 3, and of the bytes after the comment section if bit 3 is set.
fn with_id(parts: &[&[u8]]) -> Vec<u8> {
    let b = parts.concat();
    let mut h = b.clone();
    if let Some((&flags, rest)) = b.split_first()
        && flags & 8 != 0
        && let Some((size, n)) = uvarint(rest)
        && size <= (rest.len() - n) as u64
    {
        h = [&[flags & !8][..], &rest[n + size as usize..]].concat();
    }
    [&crate::xxh3::hash(&h).to_le_bytes()[..], &b].concat()
}

/// Returns `b` after its size, as a section of a dictionary.
fn sized(b: &[u8]) -> Vec<u8> {
    [uv(b.len() as u64), b.to_vec()].concat()
}

/// Returns a MinLZ block that holds `b` as it is (SPEC.md 1.1).
fn stored(b: &[u8]) -> Vec<u8> {
    if b.is_empty() {
        return vec![0];
    }
    [&[0, 0][..], b].concat()
}

/// Returns the decoded phrase book of `entries` (SPEC_DICT.md 1.4).
fn phrase_book<E: AsRef<[u8]>>(entries: &[E]) -> Vec<u8> {
    let mut b = (entries.len() as u16).to_le_bytes().to_vec();
    b.extend(entries.iter().map(|e| e.as_ref().len() as u8));
    for e in entries {
        b.extend_from_slice(e.as_ref());
    }
    b
}

/// The parts of a dictionary.
#[derive(Clone, Default)]
struct TestDict {
    /// The text of the comment.
    comment: Option<Vec<u8>>,
    /// The repeat position varint.
    repeat: Option<Vec<u8>>,
    /// The tables section after its size.
    tables: Option<Vec<u8>>,
    /// The entries of the phrase book.
    entries: Option<Vec<Vec<u8>>>,
    content: Vec<u8>,
}

impl TestDict {
    fn bytes(&self) -> Vec<u8> {
        let (mut flags, mut b) = (0u8, Vec::new());
        if let Some(c) = &self.comment {
            flags |= 8;
            b.extend(sized(&stored(c)));
        }
        if let Some(r) = &self.repeat {
            flags |= 1;
            b.extend_from_slice(r);
        }
        if let Some(t) = &self.tables {
            flags |= 2;
            b.extend(sized(t));
        }
        if let Some(e) = &self.entries {
            flags |= 4;
            b.extend(sized(&stored(&phrase_book(e))));
        }
        with_id(&[&[flags], &b, &stored(&self.content)])
    }

    fn parse(&self) -> RefDict {
        parse_dict(&self.bytes()).unwrap()
    }
}

/// Returns `n` entries: entry `i` is `<i>`, but entry 0 is empty and entry 3 is 64 bytes.
fn test_entries(n: usize) -> Vec<Vec<u8>> {
    let mut e: Vec<Vec<u8>> = (0..n).map(|i| format!("<{i}>").into_bytes()).collect();
    e[0].clear();
    e[3] = vec![b'@'; 64];
    e
}

/// The group and in-group length of each match length code of type 4 token tables, copied from
/// SPEC_DICT.md 2.4.
const SPEC_TOKEN_CLASS: [usize; 50] = [
    0, 1, 1, 1, 2, 3, 4, 5, 6, 7, 7, 8, 8, 9, 9, 9, //
    9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, //
    12, 13, 14, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 17, 17, //
    17, 17,
];
const SPEC_TOKEN_IN_CLASS: [usize; 50] = [
    0, 1, 2, 2, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, //
    2, 3, 3, 3, 3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 3, //
    0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, //
    2, 2,
];

/// Returns the code lengths that the 30 class lengths `l` of a type 4 token table give
/// (SPEC_DICT.md 2.4).
fn token_lens(l: &[usize]) -> [u8; 256] {
    let mut lens = [0; 256];
    for t in 0..=MAX_ENTRY_TOKEN {
        let c = t >> 2;
        let f = match c {
            34.. => l[26 + (t & 3)],
            32.. => l[22 + (t & 3)],
            _ => l[18 + (t & 3)],
        };
        let g = l[SPEC_TOKEN_CLASS[c]];
        if g != 0 && f != 0 {
            lens[t] = (g + SPEC_TOKEN_IN_CLASS[c] + f) as u8;
        }
    }
    lens
}

/// Stores lengths as tables do: two per byte, the first in the low nibble (SPEC_SIMD.md 2.3).
fn nibbles_of(l: impl IntoIterator<Item = usize>) -> Vec<u8> {
    let l: Vec<usize> = l.into_iter().collect();
    let mut b = vec![0; l.len().div_ceil(2)];
    for (i, &v) in l.iter().enumerate() {
        b[i / 2] |= (v as u8) << (4 * (i % 2));
    }
    b
}

fn lens_nibbles(lens: &[u8]) -> Vec<u8> {
    nibbles_of(lens.iter().map(|&v| v as usize))
}

/// Returns the valid values of stream `k`, in type 4 blocks if `entries` is set.
fn stream_values(k: usize, entries: bool) -> Vec<usize> {
    let s = &SIMD_STREAMS[k];
    let hi = if k == STREAM_TOKENS && entries {
        MAX_ENTRY_TOKEN
    } else {
        s.hi
    };
    (s.lo..=hi)
        .filter(|&x| k != STREAM_TOKENS || x >> 2 < 34 || x & 1 == 0)
        .collect()
}

/// Returns a complete code of `vals`, with lengths k or k+1, the first values shorter.
fn uniform_lens(vals: &[usize]) -> [u8; 256] {
    let mut lens = [0; 256];
    for (i, n) in in_class_lengths(vals.len()).into_iter().enumerate() {
        lens[vals[i]] = n as u8;
    }
    lens
}

/// Returns Huffman code lengths of `vals`, the last values shorter.
fn skewed_lens(vals: &[usize]) -> [u8; 256] {
    let mut h = [0u64; 256];
    for (i, &v) in vals.iter().enumerate() {
        h[v] = i as u64 + 1;
    }
    let mut lens = [0; 256];
    assert!(build_lengths(&h, &mut lens));
    lens
}

fn to_lens(l: [usize; 256]) -> [u8; 256] {
    l.map(|v| v as u8)
}

/// How a stream of a hand-made SIMD block is stored: its mode, the table `tab` after its entry, and
/// the code lengths `lens` of its pivco block. Without `lens` the values are stored as they are,
/// whatever the mode. Dictionary tables are codings too, with their table mode.
#[derive(Clone, Default)]
struct Coding {
    mode: usize,
    tab: Vec<u8>,
    lens: Option<[u8; 256]>,
}

impl Coding {
    /// A coding with a table the entry selects: a dictionary table, or the current table.
    fn select(mode: usize, lens: Option<[u8; 256]>) -> Coding {
        Coding {
            mode,
            tab: Vec::new(),
            lens,
        }
    }

    /// Returns the stored data of the values `vals`; tokens and literal blocks store their number
    /// first (SPEC_SIMD.md 2.2).
    fn data(&self, vals: &[u8], number: bool) -> Vec<u8> {
        let Some(lens) = &self.lens else {
            return vals.to_vec();
        };
        let mut b = Vec::new();
        if number {
            b.extend_from_slice(&(vals.len() as u16).to_le_bytes());
        }
        let mut t = Table::default();
        t.set_lengths(lens).unwrap();
        let mut h = [0u64; 256];
        for &v in vals {
            h[v as usize] += 1;
        }
        let mut blk = vec![0; t.block_size(&h).unwrap()];
        Encoder::default().encode(&mut blk, vals, &t).unwrap();
        b.extend(blk);
        b
    }
}

/// Returns a table of code lengths of stream `k`, in type 4 blocks if `entries` is set.
fn code_table(k: usize, entries: bool, lens: [u8; 256]) -> Coding {
    let hi = if k == STREAM_TOKENS && entries {
        MAX_ENTRY_TOKEN
    } else {
        SIMD_STREAMS[k].hi
    };
    Coding {
        mode: MODE_CODE_LENGTHS,
        tab: lens_nibbles(&lens[..=hi]),
        lens: Some(lens),
    }
}

/// Returns a table of the class lengths `l` of stream `k` in `mode`, with the token layout of
/// type 4.
fn class_table(k: usize, mode: usize, l: &[usize]) -> Coding {
    let lens = if k == STREAM_TOKENS {
        token_lens(l)
    } else if mode == MODE_DELTA_LENGTHS {
        to_lens(DELTA_CLASSES.lengths(l))
    } else {
        to_lens(SIMD_STREAMS[k].classes.lengths(l))
    };
    Coding {
        mode,
        tab: nibbles_of(l.iter().copied()),
        lens: Some(lens),
    }
}

/// The group lengths of type 4 token tables, a complete code.
fn token_groups() -> Vec<usize> {
    in_class_lengths(ENTRY_TOKEN_GROUPS.0.len())
}

/// Returns the class lengths of a type 4 token table: `groups`, then `flags`.
fn token_classes(groups: &[usize], flags: &[usize]) -> Vec<usize> {
    [groups, flags].concat()
}

/// Returns 4 dictionary tables for each chunk stream, and 3 for the literals, in every mode: two of
/// code lengths and two of class lengths, and code, class and delta class lengths for the literals.
/// Each codes all the values of its stream.
fn full_tables() -> [Vec<Coding>; STREAM_LITERALS + 1] {
    let mut tabs: [Vec<Coding>; STREAM_LITERALS + 1] = Default::default();
    for k in TABLE_STREAMS {
        let vals = stream_values(k, true);
        let cl = if k == STREAM_TOKENS {
            token_classes(&token_groups(), &[2, 2, 2, 2, 2, 2, 2, 2, 1, 0, 1, 0])
        } else {
            in_class_lengths(SIMD_STREAMS[k].classes.0.len())
        };
        if k == STREAM_LITERALS {
            tabs[k] = vec![
                code_table(k, true, uniform_lens(&vals)),
                class_table(k, MODE_CLASS_LENGTHS, &cl),
                class_table(
                    k,
                    MODE_DELTA_LENGTHS,
                    &in_class_lengths(DELTA_CLASSES.0.len()),
                ),
            ];
            continue;
        }
        let cl2 = match k {
            STREAM_TOKENS => {
                let mut g = token_groups();
                g.reverse();
                token_classes(&g, &[1, 2, 3, 3, 3, 3, 2, 1, 1, 0, 1, 0])
            }
            STREAM_ESCAPES => vec![8, 8, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2],
            _ => cl.iter().rev().copied().collect(),
        };
        tabs[k] = vec![
            code_table(k, true, uniform_lens(&vals)),
            class_table(k, MODE_CLASS_LENGTHS, &cl),
            code_table(k, true, skewed_lens(&vals)),
            class_table(k, MODE_CLASS_LENGTHS, &cl2),
        ];
    }
    tabs
}

/// Returns the dictionary tables section of `tabs`, after its size (SPEC_DICT.md 1.3).
fn tables_section(tabs: &[Vec<Coding>; STREAM_LITERALS + 1]) -> Vec<u8> {
    let mut b: Vec<u8> = TABLE_STREAMS.iter().map(|&k| tabs[k].len() as u8).collect();
    for k in TABLE_STREAMS {
        for t in &tabs[k] {
            b.push(t.mode as u8);
            b.extend_from_slice(&t.tab);
        }
    }
    b
}

/// An operation of a hand-made SIMD block: its literals as they decode, then `ml` bytes from
/// offset `off`, or the entry `entry`. An `off` of 0 repeats the last offset.
#[derive(Clone, Default)]
struct Sop {
    lits: Vec<u8>,
    ml: usize,
    off: usize,
    entry: Option<usize>,
}

/// An operation with literals and a match.
fn op(lits: &str, off: usize, ml: usize) -> Sop {
    Sop {
        lits: lits.into(),
        ml,
        off,
        entry: None,
    }
}

/// An entry operation.
fn ent(lits: &str, num: usize) -> Sop {
    Sop {
        lits: lits.into(),
        entry: Some(num),
        ..Sop::default()
    }
}

/// A chunk of a hand-made SIMD block: its flags, the values of its streams and how they are stored.
struct SimdChunk {
    flags: u8,
    vals: [Vec<u8>; STREAM_OFFSET_BITS + 1],
    code: [Coding; STREAM_OFFSET_BITS + 1],
}

/// A literal block of `n` literals of a hand-made SIMD block.
struct LitBlock {
    n: usize,
    code: Coding,
}

/// Makes SIMD blocks that use a dictionary. It runs their operations after the content as
/// SPEC_SIMD.md and SPEC_DICT.md say, and records the values of their streams and their output.
struct SimdBuilder<'d> {
    d: &'d RefDict,
    /// The content, then the output.
    out: Vec<u8>,
    repeat: usize,
    /// The literals as stored: differences in delta chunks.
    lits: Vec<u8>,
    chunks: Vec<SimdChunk>,
}

/// Returns the code of a length, and stores its escape in `c`.
fn length_code(c: &mut SimdChunk, n: usize) -> u8 {
    if n < 33 {
        return n as u8;
    }
    c.vals[STREAM_ESCAPES].push((n - 33) as u8);
    33
}

/// Adds the `n` raw bits of `v` to the offset bits of `c`, which hold `nbits` bits.
fn put_bits(c: &mut SimdChunk, nbits: &mut usize, v: usize, n: usize) {
    let bits = &mut c.vals[STREAM_OFFSET_BITS];
    for i in 0..n {
        if nbits.is_multiple_of(8) {
            bits.push(0);
        }
        bits[*nbits / 8] |= (((v >> i) & 1) as u8) << (*nbits % 8);
        *nbits += 1;
    }
}

/// Returns the offset symbol of `off`, and its raw bits and their number (SPEC_SIMD.md 4.4).
fn offset_symbol(off: usize) -> (u8, usize, usize) {
    if off < 16 {
        return (off as u8, 0, 0);
    }
    let hb = off.ilog2() as usize;
    let nb = hb - 3;
    (
        (8 * hb + (off >> nb) - 8 - 16) as u8,
        off & ((1 << nb) - 1),
        nb,
    )
}

/// Appends `v` as a reverse varint (SPEC_SIMD.md 2.1).
fn append_rvarint(b: &mut Vec<u8>, v: usize) {
    let mut r = uv(v as u64);
    r.reverse();
    b.extend(r);
}

impl<'d> SimdBuilder<'d> {
    fn new(d: &'d RefDict) -> Self {
        SimdBuilder {
            d,
            out: d.content.clone(),
            repeat: d.repeat,
            lits: Vec::new(),
            chunks: Vec::new(),
        }
    }

    /// Runs `ops` as a chunk with `flags`, and returns it, so its coding can be set.
    fn chunk(&mut self, flags: u8, ops: &[Sop]) -> &mut SimdChunk {
        let mut c = SimdChunk {
            flags,
            vals: Default::default(),
            code: Default::default(),
        };
        let mut nbits = 0;
        for op in ops {
            let mut tok = 0u8;
            if !op.lits.is_empty() {
                tok |= 2;
                let n = length_code(&mut c, op.lits.len());
                c.vals[STREAM_LIT_LENS].push(n);
                let p = self.out.len();
                let r = if flags & 2 != 0 {
                    self.repeat.max(32).min(p)
                } else {
                    self.repeat.min(p)
                };
                for (j, &b) in op.lits.iter().enumerate() {
                    let mut v = b;
                    if flags & 1 != 0 && j < 32 && r > 0 {
                        v = v.wrapping_sub(self.out[p - r + j % r]);
                    }
                    self.lits.push(v);
                    self.out.push(b);
                }
            }
            if let Some(num) = op.entry {
                let n = (num + 1).ilog2() as usize;
                tok |= ((34 + n) << 2) as u8;
                put_bits(&mut c, &mut nbits, num + 1 - (1 << n), n);
                if let Some(e) = self.d.entries.as_ref().and_then(|e| e.get(num)) {
                    self.out.extend_from_slice(e);
                }
                c.vals[STREAM_TOKENS].push(tok);
                continue;
            }
            if op.off == 0 {
                tok |= 1;
            } else {
                let (sym, raw, nb) = offset_symbol(op.off);
                c.vals[STREAM_OFFSETS].push(sym);
                put_bits(&mut c, &mut nbits, raw, nb);
                self.repeat = op.off;
            }
            tok |= length_code(&mut c, op.ml) << 2;
            let r = if flags & 2 != 0 {
                self.repeat.max(op.ml.min(32)).min(self.out.len())
            } else {
                self.repeat.min(self.out.len())
            };
            for _ in 0..op.ml {
                // A match at position 0, which decoders reject, outputs zeros.
                let b = if r == 0 {
                    0
                } else {
                    self.out[self.out.len() - r]
                };
                self.out.push(b);
            }
            c.vals[STREAM_TOKENS].push(tok);
        }
        self.chunks.push(c);
        self.chunks.last_mut().expect("pushed")
    }

    /// Adds a chunk of `n` matches of 32 bytes at offset 1, so the block passes the 64-byte rule of
    /// SPEC_SIMD.md 1.1.
    fn pad(&mut self, n: usize) {
        let mut ops = vec![op("", 1, 32)];
        ops.resize(n, op("", 0, 32));
        self.chunk(0, &ops);
    }

    /// Returns the block of type `typ` that runs the chunks and then outputs `tail`, and its
    /// output. The literals are in literal blocks of the sizes and codings `lbs`, or else in one
    /// stored literal block.
    fn block(&self, typ: usize, tail: &[u8], lbs: &[LitBlock]) -> (Vec<u8>, Vec<u8>) {
        let lits = [&self.lits[..], tail].concat();
        let want = [&self.out[self.d.content.len()..], tail].concat();
        let (mut lz, mut recs) = (Vec::new(), Vec::new());
        for c in &self.chunks {
            recs.push(c.flags);
            for (k, vals) in c.vals.iter().enumerate() {
                let data = c.code[k].data(vals, k == STREAM_TOKENS);
                lz.extend_from_slice(&data);
                put_uvarint(&mut recs, (data.len() * 8 + c.code[k].mode) as u64);
                recs.extend_from_slice(&c.code[k].tab);
            }
        }
        if !self.chunks.is_empty() {
            lz.extend_from_slice(&recs);
            append_rvarint(&mut lz, recs.len());
        }
        let one = [LitBlock {
            n: lits.len(),
            code: Coding::default(),
        }];
        let lbs = if lbs.is_empty() && !lits.is_empty() {
            &one[..]
        } else {
            lbs
        };
        let (mut ls, mut recs, mut rest) = (Vec::new(), Vec::new(), &lits[..]);
        for l in lbs {
            let data = l.code.data(&rest[..l.n], true);
            rest = &rest[l.n..];
            ls.extend_from_slice(&data);
            put_uvarint(&mut recs, (data.len() * 8 + l.code.mode) as u64);
            recs.extend_from_slice(&l.code.tab);
        }
        ls.extend_from_slice(&recs);
        append_rvarint(&mut ls, recs.len());
        let mut blk = vec![0];
        put_uvarint(&mut blk, (typ << 24 | want.len()) as u64);
        blk.push(0);
        blk.extend_from_slice(&lz);
        blk.extend(ls);
        append_rvarint(&mut blk, lz.len());
        (blk, want)
    }
}

/// Returns the block `b` with the type `typ` and decoded size `size`.
fn with_header(b: &[u8], typ: usize, size: usize) -> Vec<u8> {
    let (_, n) = uvarint(&b[1..]).unwrap();
    let mut h = vec![0];
    put_uvarint(&mut h, (typ << 24 | size) as u64);
    [&h[..], &b[1 + n..]].concat()
}

/// Returns a MinLZ block of type `typ` with the decoded size `size` and the operations `ops`.
fn minlz_block(typ: usize, size: usize, ops: &[&[u8]]) -> Vec<u8> {
    let mut b = vec![0];
    put_uvarint(&mut b, (typ << 24 | size) as u64);
    [&b[..], &ops.concat()].concat()
}

/// Returns a type 5 entry operation with repeat length value 25-28, entry `num` and the literals
/// `lits` (SPEC_DICT.md 2.5).
fn entry_op(value: usize, num: usize, lits: &str) -> Vec<u8> {
    let mut b = vec![(value << 3 | 4) as u8];
    let nl = lits.len().wrapping_sub(1);
    match value {
        25 => b.push((num | nl << 6) as u8),
        26 => b.push(num as u8),
        27 => b.extend_from_slice(&((num | nl << 14) as u16).to_le_bytes()),
        _ => b.extend_from_slice(&(num as u16).to_le_bytes()),
    }
    b.extend_from_slice(lits.as_bytes());
    b
}

// The emitters of Go's reference encoder (internal/reference/encoder.go).

/// The size of the extra length bytes of `v`.
fn ext_size(v: usize) -> usize {
    if v < 256 {
        1
    } else if v < 65536 {
        2
    } else {
        3
    }
}

/// Literals (SPEC.md 2.1).
fn emit_literals(lits: &[u8]) -> Vec<u8> {
    let n = lits.len();
    let head = match n {
        0 => return Vec::new(),
        1..30 => vec![((n - 1) << 3) as u8],
        _ => {
            let s = ext_size(n - 30);
            [&[((28 + s) << 3) as u8][..], &(n - 30).to_le_bytes()[..s]].concat()
        }
    };
    [&head[..], lits].concat()
}

/// A repeat (SPEC.md 2.1).
fn emit_repeat(length: usize) -> Vec<u8> {
    let v = length - 1;
    if v < 29 {
        return vec![(v << 3 | 4) as u8];
    }
    let s = ext_size(v - 29);
    [
        &[((28 + s) << 3 | 4) as u8][..],
        &(v - 29).to_le_bytes()[..s],
    ]
    .concat()
}

/// A copy1 (SPEC.md 2.3), and a repeat for lengths above 273.
fn emit_copy1(offset: usize, length: usize) -> Vec<u8> {
    let o = (offset - 1) << 6 | 1;
    if length <= 18 {
        return ((o | (length - 4) << 2) as u16).to_le_bytes().to_vec();
    }
    if length <= 273 {
        let tag = ((o | 15 << 2) as u16).to_le_bytes();
        return [&tag[..], &[(length - 18) as u8]].concat();
    }
    let tag = ((o | 14 << 2) as u16).to_le_bytes();
    [&tag[..], &emit_repeat(length - 18)].concat()
}

/// A copy2 (SPEC.md 2.4).
fn emit_copy2(offset: usize, length: usize) -> Vec<u8> {
    let (l, o) = (length - 4, ((offset - 64) as u16).to_le_bytes());
    if l <= 60 {
        return [&[(l << 2 | 2) as u8][..], &o].concat();
    }
    let s = ext_size(l - 60);
    [
        &[((60 + s) << 2 | 2) as u8][..],
        &o,
        &(l - 60).to_le_bytes()[..s],
    ]
    .concat()
}

/// A copy3 with the fused literals `lits` (SPEC.md 2.5.2).
fn emit_copy3(offset: usize, length: usize, lits: &[u8]) -> Vec<u8> {
    let (l, enc) = (length - 4, 7 | lits.len() << 3 | (offset - 65536) << 11);
    let (code, ext) = if l <= 60 {
        (l, Vec::new())
    } else {
        let s = ext_size(l - 60);
        (60 + s, (l - 60).to_le_bytes()[..s].to_vec())
    };
    [&((enc | code << 5) as u32).to_le_bytes()[..], &ext, lits].concat()
}

/// A fused copy2 with the literals `lits` (SPEC.md 2.5.1), and a repeat for lengths above 11.
fn emit_copy_lits2(lits: &[u8], offset: usize, length: usize) -> Vec<u8> {
    let l = length - 4;
    let tag = |l: usize| (3 | l << 5 | (lits.len() - 1) << 3) as u8;
    let o = ((offset - 64) as u16).to_le_bytes();
    if l > 7 {
        return [&[tag(7)][..], &o, lits, &emit_repeat(l - 7)].concat();
    }
    [&[tag(l)][..], &o, lits].concat()
}

/// Returns `src` as a block of `level`, which must be of type `typ`.
fn encode_level(src: &[u8], level: Level, typ: usize) -> Vec<u8> {
    let mut b = Vec::new();
    crate::encode(&mut b, src, level).unwrap();
    let (v, _) = uvarint(&b[1..]).unwrap();
    assert_eq!(v >> 24, typ as u64, "block of {level:?}");
    b
}

/// Compares the token layout of type 4 tables with the arrays in SPEC_DICT.md 2.4, and with the
/// Go repository's spec when it is checked out next to this one.
#[test]
fn dict_token_layout_spec() {
    let (mut class, mut inc) = ([0; 50], [0; 50]);
    for (c, vals) in ENTRY_TOKEN_GROUPS.0.iter().enumerate() {
        for (i, n) in in_class_lengths(vals.len()).into_iter().enumerate() {
            (class[vals[i]], inc[vals[i]]) = (c, n);
        }
    }
    assert_eq!((class, inc), (SPEC_TOKEN_CLASS, SPEC_TOKEN_IN_CLASS));
    let go = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../minlz/SPEC_DICT.md");
    // Miri isolates the file system.
    if cfg!(miri) {
        return;
    }
    let Ok(spec) = std::fs::read_to_string(go) else {
        return;
    };
    let spec = spec.replace('\r', "");
    for (head, want) in [
        ("Class, match length codes 0-49:\n", SPEC_TOKEN_CLASS),
        (
            "In-class length, match length codes 0-49:\n",
            SPEC_TOKEN_IN_CLASS,
        ),
    ] {
        let at = spec.find(head).expect(head) + head.len();
        let got: Vec<usize> = spec[at..]
            .lines()
            .take_while(|l| !l.is_empty() && !l.starts_with('`'))
            .flat_map(|l| l.split([',', ' ']))
            .filter(|f| !f.is_empty())
            .map(|f| f.parse().unwrap())
            .collect();
        assert_eq!(got, want, "{head}");
    }
}

/// Parses valid dictionaries, with every section and every form of block (SPEC_DICT.md 1).
#[test]
#[cfg_attr(miri, ignore = "encodes and parses large dictionaries, no unsafe code")]
fn parse_dict_valid() {
    let content = "dictionary content ".repeat(20).into_bytes();
    let simd_block = encode_level(&content, Level::SmallestSimd, 1);
    let entries = test_entries(300);
    let book = phrase_book(&entries);
    let simd_book = encode_level(&book, Level::SmallestSimd, 1);
    let minlz_book = encode_level(&book, Level::Smallest, 0);
    let full = full_tables();
    let text = "a comment, é\n".repeat(20);
    let minlz_comment = encode_level(text.as_bytes(), Level::Smallest, 0);
    let simd_comment = encode_level(text.as_bytes(), Level::SmallestSimd, 1);
    let n = content.len();
    struct Case {
        name: &'static str,
        dict: Vec<u8>,
        content: Vec<u8>,
        repeat: usize,
        entries: Option<Vec<Vec<u8>>>,
        tables: [usize; 5],
        comment: String,
    }
    let case = |name, dict, content: &[u8], repeat| Case {
        name,
        dict,
        content: content.to_vec(),
        repeat,
        entries: None,
        tables: [0; 5],
        comment: String::new(),
    };
    let all = TestDict {
        tables: Some(tables_section(&full)),
        entries: Some(entries.clone()),
        content: content.clone(),
        repeat: Some(uv(7)),
        ..TestDict::default()
    };
    let one_value = [
        &[0, 0, 0, 0, 1, 2][..],
        &nibbles_of((0..256).map(|v| usize::from(v == 255))),
    ]
    .concat();
    let tests = [
        case(
            "empty comment",
            with_id(&[&[8], &sized(&[0]), &[0]]),
            &[],
            1,
        ),
        Case {
            comment: "comment".into(),
            ..case(
                "stored comment",
                with_id(&[&[9], &sized(&stored(b"comment")), &uv(2), &stored(&content)]),
                &content,
                n - 2,
            )
        },
        Case {
            comment: text.clone(),
            ..case(
                "MinLZ comment",
                with_id(&[&[8], &sized(&minlz_comment), &[0]]),
                &[],
                1,
            )
        },
        Case {
            comment: text.clone(),
            ..case(
                "SIMD comment",
                with_id(&[&[8], &sized(&simd_comment), &[0]]),
                &[],
                1,
            )
        },
        Case {
            comment: "ü".repeat(8192),
            ..case(
                "comment of 16384 bytes",
                TestDict {
                    comment: Some("ü".repeat(8192).into_bytes()),
                    ..TestDict::default()
                }
                .bytes(),
                &[],
                1,
            )
        },
        Case {
            comment: "c".into(),
            entries: Some(entries.clone()),
            tables: [4, 4, 4, 4, 3],
            ..case(
                "comment and all sections",
                TestDict {
                    comment: Some(b"c".to_vec()),
                    ..all.clone()
                }
                .bytes(),
                &content,
                n - 7,
            )
        },
        case("smallest", with_id(&[&[0, 0]]), &[], 1),
        case(
            "stored content",
            with_id(&[&[0], &stored(&content)]),
            &content,
            1,
        ),
        case(
            "repeat position 0",
            with_id(&[&[1, 0], &stored(&content)]),
            &content,
            n,
        ),
        case(
            "last repeat position",
            with_id(&[&[1], &uv(n as u64 - 1), &stored(&content)]),
            &content,
            1,
        ),
        // Uvarints need not be minimal (1).
        case(
            "long varints",
            with_id(&[
                &[3, 0x85, 0x80, 0x80, 0x00, 0x85, 0x80, 0x00, 0, 0, 0, 0, 0],
                &stored(&content),
            ]),
            &content,
            n - 5,
        ),
        case("SIMD content", with_id(&[&[0], &simd_block]), &content, 1),
        Case {
            entries: Some(Vec::new()),
            ..case(
                "empty phrase book",
                with_id(&[&[4], &sized(&stored(&phrase_book::<&[u8]>(&[]))), &[0]]),
                &[],
                1,
            )
        },
        Case {
            entries: Some(entries.clone()),
            ..case(
                "stored phrase book",
                with_id(&[&[4], &sized(&stored(&book)), &stored(&content)]),
                &content,
                1,
            )
        },
        Case {
            entries: Some(entries.clone()),
            ..case(
                "MinLZ phrase book",
                with_id(&[&[4], &sized(&minlz_book), &[0]]),
                &[],
                1,
            )
        },
        Case {
            entries: Some(entries.clone()),
            ..case(
                "SIMD phrase book",
                with_id(&[&[4], &sized(&simd_book), &[0]]),
                &[],
                1,
            )
        },
        case("no tables", with_id(&[&[2], &sized(&[0; 5]), &[0]]), &[], 1),
        Case {
            tables: [0, 0, 0, 0, 1],
            ..case(
                "one-value table",
                with_id(&[&[2], &sized(&one_value), &[0]]),
                &[],
                1,
            )
        },
        Case {
            entries: Some(entries.clone()),
            tables: [4, 4, 4, 4, 3],
            ..case("all tables", all.bytes(), &content, n - 7)
        },
    ];
    for tc in tests {
        let name = tc.name;
        let d = parse_dict(&tc.dict).unwrap_or_else(|e| panic!("{name}: {e}"));
        let id = u64::from_le_bytes(tc.dict[..8].try_into().unwrap());
        assert_eq!((d.id(), d.comment()), (id, &tc.comment[..]), "{name}");
        assert_eq!(
            (d.content(), d.repeat_offset()),
            (&tc.content[..], tc.repeat),
            "{name}"
        );
        assert_eq!(d.entries(), tc.entries.as_deref(), "{name}");
        assert_eq!(d.tables().map(|t| t.len()), tc.tables, "{name}");
    }
}

/// Checks that [`parse_dict`] rejects each case of SPEC_DICT.md A.1.
#[test]
#[cfg_attr(miri, ignore = "parses large dictionaries, no unsafe code")]
fn parse_dict_errors() {
    let content = stored(b"content");
    let tables = |counts: [u8; 5], tabs: &[&[u8]]| {
        with_id(&[
            &[2],
            &sized(&[&counts[..], &tabs.concat()].concat()),
            &content,
        ])
    };
    let book = |b: &[u8]| with_id(&[&[4], &sized(b), &content]);
    let lit_lens = |l: &[usize]| {
        let l = l.iter().copied().chain(std::iter::repeat(0)).take(34);
        [vec![MODE_CODE_LENGTHS as u8], nibbles_of(l)].concat()
    };
    let ok_lit_lens = lit_lens(&[0, 1, 1]);
    let valid = with_id(&[&[0], &content]);
    // The ID of a dictionary with a comment doesn't hash the comment (1.1).
    let hashed = [&[8][..], &sized(&stored(b"c")), &content].concat();
    let hashed_comment = [&crate::xxh3::hash(&hashed).to_le_bytes()[..], &hashed].concat();
    let mut bad_id = valid.clone();
    bad_id[3] ^= 4;
    let tok_codes = |lens: [u8; 256]| {
        [
            vec![MODE_CODE_LENGTHS as u8],
            code_table(STREAM_TOKENS, true, lens).tab,
        ]
        .concat()
    };
    let all_tokens: Vec<usize> = (0..=MAX_ENTRY_TOKEN).collect();
    let tok_classes = |groups: &[usize], flags: &[usize]| {
        let l = token_classes(groups, flags);
        tables(
            [1, 0, 0, 0, 0],
            &[&[MODE_CLASS_LENGTHS as u8], &nibbles_of(l)],
        )
    };
    let groups = token_groups();
    // Group 10, codes 17-24 with 3 in-group bits, gets 7 bits, and flags of up to 3: 13 bits.
    let long = [1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0];
    let lit_table = |t: &[u8]| tables([0, 1, 0, 0, 0], &[t]);
    let ff9 = [0xff; 9];
    let tests: Vec<(&str, Vec<u8>, &str)> = vec![
        // The dictionary ends before its content block.
        (
            "shorter than an ID",
            vec![1, 2, 3],
            "ends before its content block",
        ),
        ("only an ID", with_id(&[]), "ends before its content block"),
        (
            "no content block",
            with_id(&[&[0]]),
            "ends before its content block",
        ),
        // The ID is not the hash of the dictionary without its comment (1.1).
        ("wrong ID", bad_id, "is not the hash"),
        (
            "ID that hashes the comment",
            hashed_comment,
            "is not the hash",
        ),
        // Reserved flag bits (1).
        (
            "reserved flag 4",
            with_id(&[&[0x10], &content]),
            "reserved flags",
        ),
        (
            "reserved flag 4 with a comment",
            with_id(&[&[0x18], &sized(&[0]), &content]),
            "reserved flags",
        ),
        (
            "reserved flag 7",
            with_id(&[&[0x80], &content]),
            "reserved flags",
        ),
        // Section sizes longer than 10 bytes, above 64 bits or past the end (1).
        (
            "comment size of 11 bytes",
            with_id(&[&[8], &[0x80; 10], &[0], &content]),
            "invalid comment size",
        ),
        (
            "comment size past the end",
            with_id(&[&[8, 100], &content]),
            "comment size 100 past the end",
        ),
        (
            "section size of 11 bytes",
            with_id(&[&[2], &[0x80; 10], &[0], &content]),
            "invalid tables size",
        ),
        (
            "section size above 64 bits",
            with_id(&[&[4], &ff9, &[2], &content]),
            "invalid phrase book size",
        ),
        (
            "section size past the end",
            with_id(&[&[2, 100], &[0; 5], &content]),
            "past the end",
        ),
        (
            "no content block after a section",
            with_id(&[&[2, 5], &[0; 5]]),
            "ends before its content block",
        ),
        // A comment that is not a valid block of type 0 or 1 (1.6), above 16384 bytes, or not
        // UTF-8 (1.7).
        (
            "empty comment section",
            with_id(&[&[8, 0], &content]),
            "src length is zero",
        ),
        (
            "comment not UTF-8",
            with_id(&[&[8], &sized(&stored(b"a\xff")), &content]),
            "not valid UTF-8",
        ),
        (
            "comment with a surrogate",
            with_id(&[&[8], &sized(&stored(b"\xed\xa0\x80")), &content]),
            "not valid UTF-8",
        ),
        (
            "comment of 16385 bytes",
            with_id(&[&[8], &sized(&stored(&[0; MAX_COMMENT + 1])), &content]),
            "above 16384",
        ),
        (
            "comment header above 16384",
            with_id(&[
                &[8],
                &sized(&[&[0][..], &uv(MAX_COMMENT as u64 + 1), &[0, b'a']].concat()),
                &content,
            ]),
            "above 16384",
        ),
        (
            "corrupt comment",
            with_id(&[&[8], &sized(&[0, 5, 0x00, b'a']), &content]),
            "mismatching output size",
        ),
        (
            "comment of type 3",
            with_id(&[
                &[8],
                &sized(&[0, 0x84, 0x80, 0x80, 0x18, 0x0c, 0, 0, 1, 1]),
                &content,
            ]),
            "block of type 3",
        ),
        // A repeat position longer than 10 bytes, or not less than the size of the content (1.2).
        (
            "repeat position of 11 bytes",
            with_id(&[&[1], &[0x80; 10], &[0], &content]),
            "invalid repeat position",
        ),
        (
            "repeat position above 64 bits",
            with_id(&[&[1], &ff9, &[2], &content]),
            "invalid repeat position",
        ),
        (
            "repeat position past the end",
            with_id(&[&[1, 0x80]]),
            "invalid repeat position",
        ),
        (
            "repeat position at the content size",
            with_id(&[&[1, 7], &content]),
            "not in the content",
        ),
        (
            "repeat position with an empty content",
            with_id(&[&[1, 0, 0]]),
            "not in the content",
        ),
        (
            "no content block after a repeat position",
            with_id(&[&[1, 0]]),
            "ends before its content block",
        ),
        // Tables sections whose data does not end exactly at their size (1, 1.3).
        (
            "tables section without counts",
            with_id(&[&[2], &sized(&[0; 4]), &content]),
            "end before their counts",
        ),
        (
            "tables section with a byte after the tables",
            with_id(&[&[2], &sized(&[0; 6]), &content]),
            "after the dictionary tables",
        ),
        (
            "tables section ends in a table",
            lit_table(&ok_lit_lens[..10]),
            "runs past",
        ),
        (
            "tables section ends before a table",
            tables([0, 2, 0, 0, 0], &[&ok_lit_lens]),
            "end before table 1",
        ),
        // A count above 4, or above 3 for the literals (1.3).
        ("5 token tables", tables([5, 0, 0, 0, 0], &[]), "above 4"),
        (
            "5 literal length tables",
            tables([0, 5, 0, 0, 0], &[]),
            "above 4",
        ),
        (
            "5 offset symbol tables",
            tables([0, 0, 5, 0, 0], &[]),
            "above 4",
        ),
        ("5 escape tables", tables([0, 0, 0, 5, 0], &[]), "above 4"),
        ("4 literal tables", tables([0, 0, 0, 0, 4], &[]), "above 3"),
        // A table mode other than 2 or 3, or 2-4 for the literals (1.3).
        (
            "table mode 0",
            tables([0, 1, 0, 0, 0], &[&[0], &ok_lit_lens[1..]]),
            "in mode 0",
        ),
        (
            "table mode 1",
            tables([0, 1, 0, 0, 0], &[&[1], &ok_lit_lens[1..]]),
            "in mode 1",
        ),
        (
            "table mode 4 outside the literals",
            lit_table(&[4, 0x21, 0x43, 0x55, 0x55, 0x55]),
            "in mode 4",
        ),
        (
            "literal table mode 5",
            tables([0, 0, 0, 0, 1], &[&[5], &nibbles_of([8; 256])]),
            "in mode 5",
        ),
        // Tables that break the rules of SPEC_SIMD.md B.3, with the token layout of 2.4.
        (
            "code length above 11",
            lit_table(&lit_lens(&[0, 1, 12])),
            "above 11",
        ),
        (
            "incomplete code",
            lit_table(&lit_lens(&[0, 2, 2])),
            "not a complete code",
        ),
        (
            "over-subscribed code",
            lit_table(&lit_lens(&[0, 1, 1, 1])),
            "not a complete code",
        ),
        (
            "code outside the range",
            lit_table(&lit_lens(&[1, 1])),
            "outside the stream's range",
        ),
        ("no codes", lit_table(&lit_lens(&[])), "not a complete code"),
        (
            "class padding nibble",
            lit_table(&[3, 0x33, 0x33, 0x43, 0x44, 0x44, 0x14]),
            "pad nibble",
        ),
        (
            "token groups not complete",
            tok_classes(
                &[&groups[..17], &[0]].concat(),
                &[2, 2, 2, 2, 2, 2, 2, 2, 1, 0, 1, 0],
            ),
            "not complete codes",
        ),
        (
            "token flags not complete",
            tok_classes(&groups, &[2, 2, 2, 2, 2, 2, 2, 3, 1, 0, 1, 0]),
            "not complete codes",
        ),
        (
            "token entry flags not complete",
            tok_classes(&groups, &[2, 2, 2, 2, 2, 2, 2, 2, 1, 0, 2, 0]),
            "not complete codes",
        ),
        (
            "token entry flag 1",
            tok_classes(&groups, &[2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 0, 0]),
            "27 or 29",
        ),
        (
            "token entry flag 3 without entry groups",
            tok_classes(
                &[&in_class_lengths(14)[..], &[0; 4]].concat(),
                &[2, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0, 1],
            ),
            "27 or 29",
        ),
        (
            "token code above 11",
            tok_classes(&long, &[1, 2, 3, 3, 2, 2, 2, 2, 1, 0, 1, 0]),
            "above 11",
        ),
        (
            "token code for an entry code with bit 0",
            tables([1, 0, 0, 0, 0], &[&tok_codes(uniform_lens(&all_tokens))]),
            "code for token 137",
        ),
        (
            "type 1 token table",
            tables(
                [1, 0, 0, 0, 0],
                &[
                    &[MODE_CODE_LENGTHS as u8],
                    &lens_nibbles(&uniform_lens(&stream_values(STREAM_TOKENS, false))[..136]),
                ],
            ),
            "runs past",
        ),
        // A phrase book that is not a valid block of type 0 or 1 (1.6), or that doesn't decode to
        // exactly its count, lengths and bytes, or with a length above 64 (1.4).
        (
            "phrase book SIMD block of size 0",
            book(&[0, 0x80, 0x80, 0x80, 0x08]),
            "64 bytes smaller",
        ),
        (
            "phrase book without indicator",
            book(&[1, 2, 0, 0]),
            "first byte is not 0",
        ),
        (
            "phrase book of type 3",
            book(&[0, 0x84, 0x80, 0x80, 0x18, 0x0c, 0, 0, 1, 1]),
            "block of type 3",
        ),
        (
            "phrase book of type 6",
            book(&[0, 0x84, 0x80, 0x80, 0x30, 0x0c, 0, 0, 1, 1]),
            "block of type 6",
        ),
        (
            "corrupt phrase book",
            book(&[0, 3, 0x08, 0, 0]),
            "mismatching output size",
        ),
        (
            "empty phrase book section",
            with_id(&[&[4, 0], &content]),
            "src length is zero",
        ),
        (
            "phrase book without count",
            book(&stored(&[1])),
            "before its count",
        ),
        (
            "phrase book without lengths",
            book(&stored(&[3, 0, 1, 1])),
            "before their lengths",
        ),
        (
            "phrase book without entry bytes",
            book(&stored(&[1, 0, 5, b'a', b'b'])),
            "ends in entry 0",
        ),
        (
            "phrase book with bytes after the entries",
            book(&stored(&[1, 0, 1, b'a', b'b'])),
            "after the entries",
        ),
        (
            "entry of 65 bytes",
            book(&stored(&phrase_book(&[[0; 65]]))),
            "above 64",
        ),
        (
            "phrase book header above its limit",
            book(&[&[0][..], &uv(MAX_PHRASE_BOOK as u64 + 1), &[0, b'a']].concat()),
            "above 4259777",
        ),
        // A content that is not a valid block of type 0 or 1 (1.6), or above 128 KiB (1.5).
        (
            "content without indicator",
            with_id(&[&[0, 1]]),
            "first byte is not 0",
        ),
        (
            "content of type 3",
            with_id(&[&[0], &[0, 0x84, 0x80, 0x80, 0x18, 0x0c, 0, 0, 1, 1]]),
            "block of type 3",
        ),
        (
            "corrupt content",
            with_id(&[&[0], &[0, 5, 0x00, b'a']]),
            "mismatching output size",
        ),
        (
            "content of 128 KiB + 1",
            with_id(&[&[0], &stored(&vec![0; MAX_DICT_CONTENT + 1])]),
            "above 131072",
        ),
        (
            "content header above 128 KiB",
            with_id(&[&[0], &[0], &uv(MAX_DICT_CONTENT as u64 + 1), &[0, b'a']]),
            "above 131072",
        ),
        (
            "SIMD content header above 128 KiB",
            with_id(&[
                &[0],
                &[0],
                &uv(1 << 24 | (MAX_DICT_CONTENT as u64 + 1)),
                &[0, b'a'],
            ]),
            "above 131072",
        ),
        (
            "content header above 32 bits",
            with_id(&[&[0], &[0], &uv(1 << 32), b"a"]),
            "invalid destination size",
        ),
    ];
    for (name, dict, want) in tests {
        match parse_dict(&dict) {
            Ok(_) => panic!("{name}: no error, want {want:?}"),
            Err(e) => assert!(e.contains(want), "{name}: {e}, want {want:?}"),
        }
    }
    // The valid counterparts of some cases.
    for dict in [
        valid,
        with_id(&[&[1, 6], &content]),
        lit_table(&ok_lit_lens),
        lit_table(&[3, 0x33, 0x33, 0x43, 0x44, 0x44, 0x04]),
        tok_classes(&groups, &[2, 2, 2, 2, 2, 2, 2, 2, 1, 0, 1, 0]),
        tables(
            [1, 0, 0, 0, 0],
            &[&tok_codes(uniform_lens(&stream_values(
                STREAM_TOKENS,
                true,
            )))],
        ),
        book(&stored(&phrase_book(&[[0; 64]]))),
        with_id(&[&[0], &stored(&vec![0; MAX_DICT_CONTENT])]),
        with_id(&[&[8], &sized(&stored(&[0; MAX_COMMENT])), &content]),
    ] {
        if let Err(e) = parse_dict(&dict) {
            panic!("valid {:x?}: {e}", &dict[8..dict.len().min(40)]);
        }
    }
}

/// Decodes `blk` with `d`, and checks that it decodes to `want`.
#[track_caller]
fn check_decode(name: &str, d: Option<&RefDict>, blk: &[u8], want: &[u8]) {
    match decode_block_dict(blk, d) {
        Ok(got) => assert!(got == want, "{name}: got {got:?}, want {want:?}"),
        Err(e) => panic!("{name}: {e}"),
    }
}

/// Decodes `blk` with `d`, and checks that it fails with an error that contains `want`.
#[track_caller]
fn check_decode_err(name: &str, d: Option<&RefDict>, blk: &[u8], want: &str) {
    match decode_block_dict(blk, d) {
        Ok(_) => panic!("{name}: no error, want {want:?}"),
        Err(e) => assert!(e.contains(want), "{name}: {e}, want {want:?}"),
    }
}

/// `s` repeated to `n` bytes.
fn cycle(s: &str, n: usize) -> String {
    s.repeat(n / s.len() + 1)[..n].to_string()
}

/// Decodes hand-made blocks of types 3 and 5 (SPEC_DICT.md 2.1, 2.2, 2.5, A.2).
#[test]
#[cfg_attr(miri, ignore = "dictionaries of 128 KiB, no unsafe code")]
fn decode_block_dict_minlz() {
    let content = b"0123456789abcdefghij".to_vec();
    // The repeat offset starts at 15, at "5".
    let td = TestDict {
        content: content.clone(),
        repeat: Some(uv(5)),
        entries: Some(test_entries(300)),
        ..TestDict::default()
    };
    let d = td.parse();
    let no_phrases = TestDict {
        entries: None,
        ..td.clone()
    }
    .parse();
    let no_repeat = TestDict {
        content: b"abc".to_vec(),
        ..TestDict::default()
    }
    .parse();
    let empty = TestDict {
        entries: Some(test_entries(300)),
        ..TestDict::default()
    }
    .parse();
    let d200 = TestDict {
        content: b"0123456789".repeat(20),
        ..TestDict::default()
    }
    .parse();
    let content128k = Rng(1).bytes(MAX_DICT_CONTENT);
    let d128k = TestDict {
        content: content128k.clone(),
        ..TestDict::default()
    }
    .parse();
    let lit = |s: &str| emit_literals(s.as_bytes());
    let rep = emit_repeat;
    let at = |b: &[u8]| b.to_vec();
    let tests: Vec<(&str, &RefDict, Vec<u8>, Vec<u8>)> = vec![
        // The repeat offset starts at the repeat position (2.1).
        (
            "repeat at the block start",
            &d,
            minlz_block(3, 4, &[&rep(4)]),
            "5678".into(),
        ),
        (
            "repeat at the block start, type 5",
            &d,
            minlz_block(5, 4, &[&rep(4)]),
            "5678".into(),
        ),
        (
            "repeat at the block start without a repeat position",
            &no_repeat,
            minlz_block(3, 4, &[&rep(4)]),
            "cccc".into(),
        ),
        // Copies reach into the content (2.1).
        (
            "copy from the content start",
            &d,
            minlz_block(3, 4, &[&emit_copy1(20, 4)]),
            "0123".into(),
        ),
        (
            "copy from the content into the block",
            &d,
            minlz_block(3, 10, &[&emit_copy1(4, 10)]),
            "ghijghijgh".into(),
        ),
        (
            "copy2 from the content start",
            &d200,
            minlz_block(3, 10, &[&emit_copy2(200, 10)]),
            "0123456789".into(),
        ),
        (
            "copy3 from the content start",
            &d128k,
            minlz_block(3, 10, &[&emit_copy3(MAX_DICT_CONTENT, 10, &[])]),
            at(&content128k[..10]),
        ),
        (
            "copy3 into the content",
            &d128k,
            minlz_block(3, 70, &[&emit_copy3(1 << 16, 70, &[])]),
            at(&content128k[1 << 16..(1 << 16) + 70]),
        ),
        (
            "fused copy2 from the content start",
            &d200,
            minlz_block(3, 12, &[&emit_copy_lits2(b"ab", 202, 10)]),
            "ab0123456789".into(),
        ),
        // Repeat length values 25-28 are repeats in type 3, entries in type 5 (2.5).
        (
            "type 3 repeats of 26 and 29 bytes",
            &d,
            minlz_block(3, 55, &[&rep(26), &rep(29)]),
            cycle("56789abcdefghij", 55).into(),
        ),
        (
            "type 5 repeat in two parts",
            &d,
            minlz_block(5, 31, &[&emit_copy1(10, 4), &rep(22), &rep(5)]),
            cycle("abcdefghij", 31).into(),
        ),
        (
            "type 5 entries",
            &d,
            minlz_block(
                5,
                99,
                &[
                    &entry_op(26, 1, ""),
                    &entry_op(25, 2, "a"),
                    &entry_op(25, 1, "abcd"),
                    &entry_op(27, 100, "xy"),
                    &entry_op(27, 3, "xyz"),
                    &entry_op(28, 299, ""),
                    &entry_op(26, 0, ""),
                    &entry_op(26, 255, ""),
                    &entry_op(28, 300, ""),
                    &entry_op(28, 65535, ""),
                    &entry_op(27, 16383, "q"),
                ],
            ),
            format!("<1>a<2>abcd<1>xy<100>xyz{}<299><255>q", "@".repeat(64)).into(),
        ),
        (
            "type 5 entries keep the repeat offset",
            &d,
            minlz_block(
                5,
                14,
                &[
                    &emit_copy1(10, 4),
                    &entry_op(26, 1, ""),
                    &entry_op(28, 2, ""),
                    &rep(4),
                ],
            ),
            "abcd<1><2>abcd".into(),
        ),
        (
            "type 5 fused literals before an empty entry at the block end",
            &d,
            minlz_block(5, 42, &[&rep(40), &entry_op(25, 0, "yz")]),
            (cycle("56789abcdefghij", 40) + "yz").into(),
        ),
        (
            "type 5 fused literals before a missing entry at the block end",
            &d,
            minlz_block(5, 41, &[&rep(40), &entry_op(27, 5000, "z")]),
            (cycle("56789abcdefghij", 40) + "z").into(),
        ),
        (
            "type 5 entries with an empty content",
            &empty,
            minlz_block(5, 8, &[&entry_op(25, 1, "ab"), &entry_op(26, 2, "")]),
            "ab<1><2>".into(),
        ),
        (
            "type 3 with an empty content",
            &empty,
            minlz_block(3, 8, &[&lit("ab"), &emit_copy1(2, 6)]),
            "abababab".into(),
        ),
    ];
    for (name, d, blk, want) in &tests {
        check_decode(name, Some(d), blk, want);
    }
    // A type 3 block without length values 25-28 decodes the same as type 5 (SPEC_DICT.md
    // Appendix B).
    let blk = minlz_block(3, 12, &[&emit_copy1(10, 4), &rep(8)]);
    check_decode("type 3", Some(&d), &blk, b"abcdefghijab");
    check_decode(
        "type 3 as type 5",
        Some(&d),
        &with_header(&blk, 5, 12),
        b"abcdefghijab",
    );

    let errs: Vec<(&str, Option<&RefDict>, Vec<u8>, &str)> = vec![
        // Blocks without a dictionary or phrase book (2, A.2).
        (
            "type 3 without a dictionary",
            None,
            minlz_block(3, 4, &[&rep(4)]),
            "without a dictionary",
        ),
        (
            "type 5 without a dictionary",
            None,
            minlz_block(5, 4, &[&rep(4)]),
            "without a dictionary",
        ),
        (
            "type 5 without a phrase book",
            Some(&no_phrases),
            minlz_block(5, 4, &[&rep(4)]),
            "no phrase book",
        ),
        // Size limits (2.2).
        (
            "decoded size 0",
            Some(&d),
            minlz_block(3, 0, &[&lit("a")]),
            "decoded size 0",
        ),
        (
            "content plus decoded size above 8 MiB",
            Some(&d128k),
            minlz_block(3, MAX_BLOCK_SIZE - MAX_DICT_CONTENT + 1, &[&lit("a")]),
            "above 8 MiB",
        ),
        (
            "reserved type 6",
            Some(&d),
            minlz_block(6, 4, &[&rep(4)]),
            "reserved block type 6",
        ),
        (
            "block larger than its decoded size",
            Some(&d),
            minlz_block(3, 1, &[&lit("a")]),
            "larger than its decoded size",
        ),
        (
            "output shorter than the decoded size",
            Some(&d),
            minlz_block(3, 5, &[&rep(4)]),
            "mismatching output size",
        ),
        // A copy or repeat whose offset is larger than its position (A.2).
        (
            "copy before the content start",
            Some(&d),
            minlz_block(3, 4, &[&emit_copy1(21, 4)]),
            "copy offset 21 ",
        ),
        (
            "copy2 before the content start",
            Some(&d200),
            minlz_block(3, 10, &[&emit_copy2(201, 10)]),
            "copy offset 201 ",
        ),
        (
            "copy3 before the content start",
            Some(&d128k),
            minlz_block(3, 10, &[&emit_copy3(MAX_DICT_CONTENT + 1, 10, &[])]),
            "copy offset 131073 ",
        ),
        (
            "repeat at the block start of an empty content",
            Some(&empty),
            minlz_block(3, 4, &[&rep(4)]),
            "copy offset 1 ",
        ),
        // Truncated entry operations, and entries past the decoded size (2.5).
        (
            "type 5 entry without its number",
            Some(&d),
            minlz_block(5, 4, &[&entry_op(25, 1, "a")[..1]]),
            "unable to read its number",
        ),
        (
            "type 5 entry without the second byte of its number",
            Some(&d),
            minlz_block(5, 4, &[&entry_op(28, 1, "")[..2]]),
            "unable to read its number",
        ),
        (
            "type 5 entry without its literals",
            Some(&d),
            minlz_block(5, 8, &[&entry_op(27, 1, "abc")[..4]]),
            "unable to read its literals",
        ),
        (
            "type 5 entry past the decoded size",
            Some(&d),
            minlz_block(5, 63, &[&entry_op(26, 3, "")]),
            "exceeds dst size",
        ),
        (
            "type 5 literals past the decoded size",
            Some(&d),
            minlz_block(5, 42, &[&rep(40), &entry_op(25, 1, "abc")]),
            "literal output size exceeded",
        ),
    ];
    for (name, d, blk, want) in &errs {
        check_decode_err(name, *d, blk, want);
    }
}

/// Returns the dictionaries of the SIMD block tests: a content with a repeat position and 40000
/// entries, the same without entries, and entries alone.
fn simd_test_dicts() -> (RefDict, RefDict, RefDict) {
    let td = TestDict {
        content: "The content that blocks copy from. ".repeat(3).into_bytes(),
        repeat: Some(uv(95)),
        entries: Some(test_entries(40000)),
        ..TestDict::default()
    };
    let no_phrases = TestDict {
        entries: None,
        ..td.clone()
    };
    let empty = TestDict {
        entries: Some(test_entries(10)),
        ..TestDict::default()
    };
    (td.parse(), no_phrases.parse(), empty.parse())
}

/// Returns a block of type `typ` that runs the chunks that `ops` adds, then padding, and its
/// output.
fn build_simd(d: &RefDict, typ: usize, ops: impl FnOnce(&mut SimdBuilder)) -> (Vec<u8>, Vec<u8>) {
    let mut b = SimdBuilder::new(d);
    ops(&mut b);
    b.pad(10);
    b.block(typ, b"end", &[])
}

type Ops<'a> = Box<dyn Fn(&mut SimdBuilder) + 'a>;

/// Ops of one chunk of `ops` with `flags`.
fn chunk_of<'a>(flags: u8, ops: Vec<Sop>) -> Ops<'a> {
    Box::new(move |b| {
        b.chunk(flags, &ops);
    })
}

/// Ops of one operation with literals and a new offset, in a chunk that `set` changes.
fn one_op<'a>(set: impl Fn(&mut SimdChunk) + 'a) -> Ops<'a> {
    Box::new(move |b| set(b.chunk(0, &[op("a", 100, 4)])))
}

/// Decodes hand-made blocks of types 2 and 4 (SPEC_DICT.md 2.1-2.4, A.2).
#[test]
#[cfg_attr(miri, ignore = "dictionaries of 40000 entries, no unsafe code")]
fn decode_block_dict_simd() {
    let (d, no_phrases, empty) = simd_test_dicts();
    let content = d.content.clone();
    let n = content.len();
    let at = |r: std::ops::Range<usize>| String::from_utf8_lossy(&content[r]).into_owned();
    let tests: Vec<(&str, &RefDict, usize, Ops, String)> = vec![
        // The first operation may have no literals, and the literal section no blocks (2.1).
        (
            "first operation copies the content start, no literal blocks",
            &d,
            2,
            chunk_of(0, vec![op("", n, 32), op("", 0, 32), op("", 0, 32)]),
            at(0..32),
        ),
        // Offsets are clamped to the position, which counts from the content start (2.1).
        (
            "offset past the position clamps to the content start",
            &d,
            2,
            chunk_of(0, vec![op("", 5000, 16)]),
            at(0..16),
        ),
        // The repeat offset starts at the repeat position (2.1).
        (
            "repeat at the block start",
            &d,
            2,
            chunk_of(0, vec![op("", 0, 8)]),
            at(95..103),
        ),
        (
            "repeat at the block start, type 4",
            &d,
            4,
            chunk_of(0, vec![op("", 0, 8)]),
            at(95..103),
        ),
        (
            "no-overlap flag raises the first repeat",
            &d,
            2,
            chunk_of(2, vec![op("", 0, 16)]),
            at(89..105),
        ),
        // Delta references of the first operation are bytes of the content (2.1).
        (
            "delta literals of the first operation from the content",
            &d,
            2,
            chunk_of(1, vec![op("abcdef", 0, 0)]),
            "abcdef".into(),
        ),
        (
            "copy from the content into the block",
            &d,
            2,
            chunk_of(0, vec![op("", 4, 12)]),
            at(101..105).repeat(3),
        ),
        // Entry operations, of every entry code, and numbers past the count (2.4).
        (
            "entries",
            &d,
            4,
            Box::new(|b| {
                b.chunk(
                    0,
                    &[
                        ent("x", 1),
                        ent("", 3),
                        ent("", 0),
                        ent("", 40000),
                        ent("", 65534),
                        ent("", 32767),
                        ent("", 32766),
                        ent("", 2),
                    ],
                );
                b.chunk(1, &[op("abc", 50, 4), ent("def", 7), op("g", 0, 4)]);
            }),
            format!("x<1>{}<32767><32766><2>abc", "@".repeat(64)),
        ),
        // An empty entry at position 0 of an empty content leaves the delta references 0 (2.1).
        (
            "empty-content trap",
            &empty,
            4,
            chunk_of(1, vec![ent("", 0), op("xyz", 0, 0)]),
            "xyz".into(),
        ),
        // Entry operations are not matches, and may start at position 0 (2.1).
        (
            "entry at position 0",
            &empty,
            4,
            chunk_of(0, vec![ent("", 1)]),
            "<1>".into(),
        ),
        (
            "match of 0 bytes at position 0",
            &empty,
            2,
            chunk_of(0, vec![op("", 7, 0), op("ab", 0, 0)]),
            "ab".into(),
        ),
        (
            "empty content",
            &empty,
            2,
            chunk_of(1, vec![op("abc", 2, 4)]),
            "abcbcbc".into(),
        ),
    ];
    for (name, d, typ, ops, prefix) in &tests {
        let (blk, want) = build_simd(d, *typ, ops);
        assert!(
            want.starts_with(prefix.as_bytes()),
            "{name}: test block outputs {want:?}"
        );
        check_decode(name, Some(d), &blk, &want);
    }
    // The first case has no literals, so without the tail of build_simd its block has no literal
    // blocks.
    let mut b = SimdBuilder::new(&d);
    (tests[0].3)(&mut b);
    b.pad(10);
    assert!(b.lits.is_empty(), "test block has literals");
    let (blk, want) = b.block(2, b"", &[]);
    check_decode(tests[0].0, Some(&d), &blk, &want);

    let block = |d: &RefDict, typ: usize, ops: Ops| build_simd(d, typ, ops).0;
    let tok = |v: u8| one_op(move |c| c.vals[STREAM_TOKENS][0] = v);
    let blk2 = block(&d, 2, one_op(|_| {}));
    let blk4 = block(&d, 4, chunk_of(0, vec![ent("a", 3)]));
    // A block that ends with an entry.
    let mut eb = SimdBuilder::new(&d);
    eb.chunk(0, &[op("ab", 0, 0)]);
    eb.pad(4);
    eb.chunk(0, &[ent("", 3)]);
    let (blk_end, want_end) = eb.block(4, b"", &[]);
    check_decode(
        "type 4 that ends with an entry",
        Some(&d),
        &blk_end,
        &want_end,
    );
    let big = TestDict {
        content: vec![0; MAX_DICT_CONTENT],
        ..TestDict::default()
    }
    .parse();
    let mut sb = SimdBuilder::new(&big);
    sb.chunk(0, &[op("", 1000, 32), op("", 0, 32)]);
    let small = sb.block(2, b"", &[]).0;
    let mut nb = SimdBuilder::new(&empty);
    nb.chunk(0, &[op("a", 0, 0)]);
    nb.lits.clear();
    nb.pad(4);
    let no_lits = nb.block(1, b"", &[]).0;
    let all_tokens = uniform_lens(&(0..=MAX_ENTRY_TOKEN).collect::<Vec<_>>());
    let groups = token_groups();
    let errs: Vec<(&str, Option<&RefDict>, Vec<u8>, &str)> = vec![
        // Blocks without a dictionary or phrase book (2, A.2).
        (
            "type 2 without a dictionary",
            None,
            blk2.clone(),
            "without a dictionary",
        ),
        (
            "type 4 without a dictionary",
            None,
            blk4.clone(),
            "without a dictionary",
        ),
        (
            "type 4 without a phrase book",
            Some(&no_phrases),
            blk4,
            "no phrase book",
        ),
        // Size limits (2.2).
        (
            "decoded size 0",
            Some(&d),
            with_header(&blk2, 2, 0),
            "decoded size 0",
        ),
        (
            "content plus decoded size above 8 MiB",
            Some(&big),
            with_header(&small, 2, MAX_BLOCK_SIZE - MAX_DICT_CONTENT + 1),
            "above 8 MiB",
        ),
        (
            "64-byte rule, which counts the block alone",
            Some(&big),
            small,
            "64 bytes smaller",
        ),
        // The relaxed rules of 2.1 are only for blocks with a dictionary.
        (
            "type 1 first operation without literals",
            Some(&d),
            block(&empty, 1, chunk_of(0, vec![op("", 7, 0), op("ab", 0, 0)])),
            "first operation without literals",
        ),
        (
            "type 1 without literal blocks",
            Some(&d),
            no_lits,
            "no literal blocks",
        ),
        // A match of 1 byte or more that starts at position 0 (2.1, A.2).
        (
            "match at position 0",
            Some(&empty),
            block(&empty, 2, chunk_of(0, vec![op("", 1, 4)])),
            "at position 0",
        ),
        (
            "match at position 0 after an empty entry",
            Some(&empty),
            block(&empty, 4, chunk_of(0, vec![ent("", 0), op("", 1, 4)])),
            "at position 0",
        ),
        // A chunk outputs at least a byte per operation, checked after it runs (2.4, A.2).
        (
            "chunk outputs fewer bytes than operations",
            Some(&d),
            block(
                &d,
                4,
                chunk_of(0, vec![ent("", 0), ent("", 40000), op("a", 0, 0)]),
            ),
            "chunk outputs 1 bytes with 3 operations",
        ),
        (
            "entry past the decoded size",
            Some(&d),
            with_header(&blk_end, 4, want_end.len() - 1),
            "operation 5: output past the decoded size",
        ),
        // The raw bits of entry numbers are offset bits (2.4).
        (
            "entry number bits missing",
            Some(&d),
            block(
                &d,
                4,
                Box::new(|b| b.chunk(0, &[ent("a", 5)]).vals[STREAM_OFFSET_BITS].clear()),
            ),
            "offset bits missing",
        ),
        (
            "offset bits past the entry number",
            Some(&d),
            block(
                &d,
                4,
                Box::new(|b| b.chunk(0, &[ent("a", 5)]).vals[STREAM_OFFSET_BITS].push(0)),
            ),
            "2 bytes of offset bits",
        ),
        // Token ranges (A.2).
        (
            "token 136 in type 2",
            Some(&d),
            block(&d, 2, tok(136)),
            "value 136 outside",
        ),
        (
            "token 200 in type 4",
            Some(&d),
            block(&d, 4, tok(200)),
            "value 200 outside",
        ),
        (
            "token 137 in type 4",
            Some(&d),
            block(&d, 4, tok(137)),
            "token 137 with an entry code and bit 0 set",
        ),
        (
            "token 199 in type 4",
            Some(&d),
            block(&d, 4, tok(199)),
            "token 199 with an entry code and bit 0 set",
        ),
        // Modes that select a dictionary table the dictionary doesn't have, and offset bits in a
        // mode other than 0 (2.3, A.2).
        (
            "dictionary table of a dictionary without tables",
            Some(&d),
            block(&d, 2, one_op(|c| c.code[STREAM_TOKENS].mode = 4)),
            "selects dictionary table 0",
        ),
        (
            "literal dictionary table of a dictionary without tables",
            Some(&d),
            {
                let mut b = SimdBuilder::new(&d);
                b.chunk(0, &[op("a", 100, 4)]);
                b.pad(4);
                let lb = LitBlock {
                    n: 4,
                    code: Coding::select(5, None),
                };
                b.block(2, b"end", &[lb]).0
            },
            "selects dictionary table 0",
        ),
        (
            "offset bits in mode 4",
            Some(&d),
            block(&d, 2, one_op(|c| c.code[STREAM_OFFSET_BITS].mode = 4)),
            "offset bits in mode 4",
        ),
        (
            "offset bits in mode 5",
            Some(&d),
            block(&d, 4, one_op(|c| c.code[STREAM_OFFSET_BITS].mode = 5)),
            "reserved mode 5",
        ),
        // Token tables of type 4 blocks give entry tokens with bit 0 set no code (2.4, A.2).
        (
            "own type 4 token table with codes for entry codes with bit 0",
            Some(&d),
            block(
                &d,
                4,
                one_op(move |c| {
                    c.code[STREAM_TOKENS] = Coding {
                        mode: MODE_CODE_LENGTHS,
                        tab: lens_nibbles(&all_tokens[..=MAX_ENTRY_TOKEN]),
                        lens: Some(all_tokens),
                    }
                }),
            ),
            "code for token 137",
        ),
        (
            "own type 4 token class table with entry flag 1",
            Some(&d),
            block(
                &d,
                4,
                one_op(|c| {
                    c.code[STREAM_TOKENS] = class_table(
                        STREAM_TOKENS,
                        MODE_CLASS_LENGTHS,
                        &token_classes(&groups, &[2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 0, 0]),
                    )
                }),
            ),
            "27 or 29",
        ),
        // Type 2 keeps the token tables of type 1 (2.4).
        (
            "own type 2 token table of type 4",
            Some(&d),
            block(
                &d,
                2,
                one_op(|c| {
                    c.code[STREAM_TOKENS] = code_table(
                        STREAM_TOKENS,
                        true,
                        uniform_lens(&stream_values(STREAM_TOKENS, true)),
                    )
                }),
            ),
            "not a complete code",
        ),
    ];
    for (name, d, blk, want) in &errs {
        check_decode_err(name, *d, blk, want);
    }
    // The valid counterparts of some cases.
    let valid: Vec<(&str, usize, Ops)> = vec![
        (
            "token 135 in type 2",
            2,
            Box::new(|b| {
                let c = b.chunk(0, &[op("a", 100, 4), op("b", 0, 40)]);
                assert_eq!(c.vals[STREAM_TOKENS][1], 135, "token is not 135");
            }),
        ),
        (
            "token 198 in type 4",
            4,
            Box::new(|b| {
                let c = b.chunk(0, &[ent("a", 32767)]);
                assert_eq!(c.vals[STREAM_TOKENS][0], 198, "token is not 198");
            }),
        ),
        (
            "own type 4 token table",
            4,
            one_op(|c| {
                c.code[STREAM_TOKENS] = class_table(
                    STREAM_TOKENS,
                    MODE_CLASS_LENGTHS,
                    &token_classes(&groups, &[2, 2, 2, 2, 2, 2, 2, 2, 1, 0, 1, 0]),
                )
            }),
        ),
        (
            "own type 2 token table",
            2,
            one_op(|c| {
                c.code[STREAM_TOKENS] = code_table(
                    STREAM_TOKENS,
                    false,
                    uniform_lens(&stream_values(STREAM_TOKENS, false)),
                )
            }),
        ),
    ];
    for (name, typ, ops) in valid {
        let (blk, want) = build_simd(&d, typ, ops);
        check_decode(name, Some(&d), &blk, &want);
    }
}

/// Returns `n` operations of a chunk, with entries if `entries` is set. Each outputs at least a
/// byte, and the first gives every stream a value.
fn random_ops(rng: &mut Rng, n: usize, entries: bool) -> Vec<Sop> {
    let text = |rng: &mut Rng, n: usize| -> Vec<u8> {
        (0..n).map(|_| b"abcdefgh\x00\xff"[rng.intn(10)]).collect()
    };
    let mut ops = vec![Sop {
        lits: text(rng, 40),
        off: 100,
        ml: 40,
        entry: None,
    }];
    while ops.len() < n {
        let mut op = Sop::default();
        if rng.intn(2) == 0 {
            let k = 1 + rng.intn(40);
            op.lits = text(rng, k);
        }
        match rng.intn(4) {
            // Entry numbers of type 4 go up to 65534 (SPEC_DICT.md 2.4).
            0 if entries => {
                let limit = (1 << rng.intn(17)).min(65535);
                op.entry = Some(rng.intn(limit));
            }
            1 => op.ml = rng.intn(33),
            _ => {
                (op.off, op.ml) = (1 + rng.intn(3000), rng.intn(60));
                if op.ml > 32 {
                    op.off = op.off.max(32);
                }
            }
        }
        if op.lits.is_empty() && (op.entry.is_some() || op.ml == 0) {
            op.lits = b"x".to_vec();
        }
        ops.push(op);
    }
    ops
}

const CHUNK_STREAMS: [usize; 4] = [
    STREAM_TOKENS,
    STREAM_LIT_LENS,
    STREAM_OFFSETS,
    STREAM_ESCAPES,
];

/// Decodes blocks that select every dictionary table of every mode, and tables of their own
/// (SPEC_DICT.md 2.3).
#[test]
#[cfg_attr(miri, ignore = "dictionaries of 40000 entries, no unsafe code")]
fn decode_block_dict_tables() {
    let (d, _, _) = simd_test_dicts();
    let full = full_tables();
    let dt = TestDict {
        content: d.content.clone(),
        repeat: Some(uv(95)),
        entries: Some(test_entries(40000)),
        tables: Some(tables_section(&full)),
        ..TestDict::default()
    }
    .parse();
    let mut rng = Rng(1);
    let sel = |mode: usize, k: usize, i: usize| Coding::select(mode, full[k][i].lens);

    // Type 4: chunks that select tables 0-3 of each stream, then a chunk with tables of its own,
    // one with dictionary tables 1, and one with the current tables, which are the block's own.
    let mut b = SimdBuilder::new(&dt);
    for i in 0..4 {
        let c = b.chunk(i as u8 & 1, &random_ops(&mut rng, 40, true));
        for k in CHUNK_STREAMS {
            c.code[k] = sel(4 + i, k, i);
        }
    }
    let own = [
        class_table(
            STREAM_TOKENS,
            MODE_CLASS_LENGTHS,
            &token_classes(&token_groups(), &[1, 2, 3, 3, 2, 2, 2, 2, 1, 0, 1, 0]),
        ),
        code_table(
            STREAM_LIT_LENS,
            true,
            skewed_lens(&stream_values(STREAM_LIT_LENS, true)),
        ),
        class_table(
            STREAM_OFFSETS,
            MODE_CLASS_LENGTHS,
            &in_class_lengths(SIMD_STREAMS[STREAM_OFFSETS].classes.0.len()),
        ),
        code_table(
            STREAM_ESCAPES,
            true,
            skewed_lens(&stream_values(STREAM_ESCAPES, true)),
        ),
    ];
    for mode in [None, Some(5), Some(MODE_CURRENT)] {
        let c = b.chunk(0, &random_ops(&mut rng, 40, true));
        for k in CHUNK_STREAMS {
            c.code[k] = match mode {
                None => own[k].clone(),
                Some(5) => sel(5, k, 1),
                Some(m) => Coding::select(m, own[k].lens),
            };
        }
    }
    b.pad(4);
    let own_lits = code_table(
        STREAM_LITERALS,
        true,
        skewed_lens(&stream_values(STREAM_LITERALS, true)),
    );
    let own_delta = class_table(
        STREAM_LITERALS,
        MODE_DELTA_LENGTHS,
        &[4, 4, 3, 3, 3, 3, 3, 3, 3],
    );
    let n = b.lits.len() / 8;
    let lb = |n, code| LitBlock { n, code };
    let lbs = [
        lb(n, sel(5, STREAM_LITERALS, 0)),
        lb(n, sel(6, STREAM_LITERALS, 1)),
        lb(n, sel(7, STREAM_LITERALS, 2)),
        lb(n, own_lits.clone()),
        lb(n, sel(6, STREAM_LITERALS, 1)),
        lb(n, Coding::select(MODE_CURRENT, own_lits.lens)),
        lb(n, own_delta.clone()),
        lb(
            b.lits.len() - 7 * n,
            Coding::select(MODE_CURRENT, own_delta.lens),
        ),
    ];
    let (blk, want) = b.block(4, b"", &lbs);
    check_decode("type 4", Some(&dt), &blk, &want);

    // Type 2: tokens of dictionary tables, which have codes for tokens 136-199, then of the
    // block's own table, of dictionary table 2, and of the current table, the block's own.
    let mut b = SimdBuilder::new(&dt);
    for i in 0..4 {
        b.chunk(0, &random_ops(&mut rng, 30, false)).code[STREAM_TOKENS] =
            sel(4 + i, STREAM_TOKENS, i);
    }
    let own_tok = code_table(
        STREAM_TOKENS,
        false,
        uniform_lens(&stream_values(STREAM_TOKENS, false)),
    );
    b.chunk(0, &random_ops(&mut rng, 30, false)).code[STREAM_TOKENS] = own_tok.clone();
    b.chunk(0, &random_ops(&mut rng, 30, false)).code[STREAM_TOKENS] = sel(6, STREAM_TOKENS, 2);
    b.chunk(0, &random_ops(&mut rng, 30, false)).code[STREAM_TOKENS] =
        Coding::select(MODE_CURRENT, own_tok.lens);
    b.pad(4);
    let (blk, want) = b.block(2, b"end", &[]);
    check_decode("type 2", Some(&dt), &blk, &want);

    // A dictionary table does not become the current table.
    let mut b = SimdBuilder::new(&dt);
    b.chunk(0, &random_ops(&mut rng, 10, false)).code[STREAM_TOKENS] = sel(4, STREAM_TOKENS, 0);
    b.chunk(0, &random_ops(&mut rng, 10, false)).code[STREAM_TOKENS] =
        sel(MODE_CURRENT, STREAM_TOKENS, 0);
    b.pad(4);
    let (blk, _) = b.block(2, b"end", &[]);
    check_decode_err(
        "mode 1 after only a dictionary table",
        Some(&dt),
        &blk,
        "no current table",
    );

    // A type 2 block may select a token table with codes for tokens 136-199, but must not have
    // them.
    let mut b = SimdBuilder::new(&dt);
    let c = b.chunk(0, &[op("a", 100, 4)]);
    c.code[STREAM_TOKENS] = sel(4, STREAM_TOKENS, 0);
    c.vals[STREAM_TOKENS][0] = 34 << 2 | 2;
    c.vals[STREAM_OFFSETS].clear();
    b.pad(4);
    let (blk, _) = b.block(2, b"end", &[]);
    check_decode_err(
        "type 2 entry token of a dictionary table",
        Some(&dt),
        &blk,
        "value 138 outside",
    );

    // Tables the dictionary doesn't have.
    let mut few: [Vec<Coding>; STREAM_LITERALS + 1] = Default::default();
    few[STREAM_TOKENS] = full[STREAM_TOKENS][..1].to_vec();
    few[STREAM_LITERALS] = full[STREAM_LITERALS][..1].to_vec();
    let small = TestDict {
        content: d.content.clone(),
        entries: Some(test_entries(10)),
        tables: Some(tables_section(&few)),
        ..TestDict::default()
    }
    .parse();
    for (name, k, mode) in [
        ("token table 1", STREAM_TOKENS, 5),
        ("literal length table 0", STREAM_LIT_LENS, 4),
        ("escape table 3", STREAM_ESCAPES, 7),
        ("literal table 1", STREAM_LITERALS, 6),
    ] {
        let mut b = SimdBuilder::new(&small);
        b.chunk(0, &random_ops(&mut rng, 10, true));
        let mut lb = LitBlock {
            n: b.lits.len(),
            code: Coding::default(),
        };
        if k == STREAM_LITERALS {
            lb.code.mode = mode;
        } else {
            b.chunks[0].code[k].mode = mode;
        }
        b.pad(4);
        let (blk, _) = b.block(4, b"", std::slice::from_ref(&lb));
        check_decode_err(
            &format!("missing {name}"),
            Some(&small),
            &blk,
            "which the dictionary doesn't have",
        );
        // With the table the dictionary has, the block decodes.
        match k {
            STREAM_LITERALS => lb.code = sel(5, STREAM_LITERALS, 0),
            STREAM_TOKENS => b.chunks[0].code[k] = sel(4, STREAM_TOKENS, 0),
            _ => b.chunks[0].code[k] = Coding::default(),
        }
        let (blk, want) = b.block(4, b"", &[lb]);
        check_decode(&format!("present {name}"), Some(&small), &blk, &want);
    }
}

/// Returns `n` bytes of text with repeats, which the encoders compress.
fn text_data(n: usize) -> Vec<u8> {
    const WORDS: [&str; 12] = [
        "the ",
        "dictionary ",
        "content ",
        "of ",
        "a ",
        "block ",
        "copies ",
        "from ",
        "entries ",
        "\"tables\": ",
        "0x7f, ",
        "\n",
    ];
    let mut rng = Rng(7);
    let mut b = Vec::new();
    while b.len() < n {
        b.extend_from_slice(WORDS[rng.intn(WORDS.len())].as_bytes());
        if rng.intn(16) == 0 {
            b.extend(format!("{} ", rng.next() % 100_000).into_bytes());
        }
    }
    b.truncate(n);
    b
}

/// Returns the block type of `blk`, or 0.
fn block_type(blk: &[u8]) -> usize {
    match blk {
        [0, rest @ ..] => uvarint(rest).map_or(0, |(v, _)| (v >> 24) as usize),
        _ => 0,
    }
}

/// Decodes blocks of type 1 as type 2, and of type 0 as type 3, with an empty content and no repeat
/// position, which makes them decode the same (SPEC_DICT.md 2.1).
#[test]
#[cfg_attr(miri, ignore = "encodes blocks of 250 KiB, no unsafe code")]
fn decode_block_dict_relabel() {
    let d = TestDict {
        entries: Some(test_entries(10)),
        ..TestDict::default()
    }
    .parse();
    let data = text_data(250 << 10);
    let levels = [
        (Level::SuperFastSimd, 1, 2),
        (Level::BalancedSimd, 1, 2),
        (Level::SmallestSimd, 1, 2),
        (Level::Fastest, 0, 3),
        (Level::Smallest, 0, 3),
    ];
    for (level, from, to) in levels {
        let mut relabeled = 0;
        for n in [4 << 10, 64 << 10, 250 << 10] {
            let mut blk = Vec::new();
            crate::encode(&mut blk, &data[..n], level).unwrap();
            if block_type(&blk) != from {
                continue;
            }
            relabeled += 1;
            let got = decode_block_dict(&with_header(&blk, to, n), Some(&d));
            assert!(
                got.as_deref() == Ok(&data[..n]),
                "{level:?}, {n} bytes: {got:?}"
            );
        }
        assert!(relabeled > 0, "{level:?}: no block to relabel");
    }
}

/// Decodes blocks of types 0 and 1 with and without a dictionary, as without one.
#[test]
#[cfg_attr(miri, ignore = "blocks of 8 MiB, no unsafe code")]
fn decode_block_dict_types01() {
    let (d, _, _) = simd_test_dicts();
    let data = text_data(64 << 10);
    let mut blocks = vec![stored(&data)];
    for level in [Level::Fastest, Level::BalancedSimd] {
        let mut b = Vec::new();
        crate::encode(&mut b, &data, level).unwrap();
        blocks.push(b);
    }
    for blk in &blocks {
        for dict in [None, Some(&d)] {
            check_decode("type 0 or 1", dict, blk, &data);
        }
        assert_eq!(decode_block_dict(blk, None), Ok(data.clone()));
    }
    for blk in [&[0][..], &[0, 0, b'a']] {
        assert_eq!(decode_block_dict(blk, Some(&d)), decode_block(blk));
        assert!(decode_block(blk).is_ok(), "{blk:x?}");
    }
    // The empty block is only 00: decoded size 0 needs bytes after it (SPEC.md 1.1).
    assert!(
        decode_block_dict(&[0, 0], Some(&d)).is_err(),
        "00 00 decodes"
    );
    assert!(
        decode_block(&[0, 0]).is_err(),
        "00 00 decodes without a dictionary"
    );
    // Stored blocks hold at most 8 MiB, like others (SPEC.md 1.1).
    struct NoOp;
    impl DictWalker for NoOp {}
    for n in [MAX_BLOCK_SIZE, MAX_BLOCK_SIZE + 1] {
        let blk = stored(&vec![0; n]);
        for got in [
            decode_block(&blk),
            decode_block_dict(&blk, Some(&d)),
            walk_block_dict(&blk, Some(&d), &mut NoOp),
        ] {
            assert_eq!(
                got.is_ok(),
                n == MAX_BLOCK_SIZE,
                "stored block of {n} bytes"
            );
        }
    }
}

/// An operation that [`walk_block_dict`] reports: literals, a copy (`off` > 0) or an entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WalkOp {
    pos: usize,
    n: usize,
    off: usize,
    num: Option<usize>,
    repeat: bool,
}

fn wop(pos: usize, n: usize, off: usize, num: Option<usize>, repeat: bool) -> WalkOp {
    WalkOp {
        pos,
        n,
        off,
        num,
        repeat,
    }
}

/// Collects the operations of a block, with the length of each entry.
struct Collect<'a> {
    d: &'a RefDict,
    ops: Vec<WalkOp>,
}

impl DictWalker for Collect<'_> {
    fn literals(&mut self, pos: usize, n: usize) {
        self.ops.push(wop(pos, n, 0, None, false));
    }

    fn copy(&mut self, pos: usize, n: usize, off: usize, repeat: bool) {
        self.ops.push(wop(pos, n, off, None, repeat));
    }

    fn entry(&mut self, pos: usize, num: usize) {
        let n = self
            .d
            .entries()
            .and_then(|e| e.get(num))
            .map_or(0, Vec::len);
        self.ops.push(wop(pos, n, 0, Some(num), false));
    }
}

/// Walks `blk`, a block that may use `d`, and checks that its operations tile its output `want`
/// in order, that each copy copies from its offset, and each entry its entry. It returns the
/// operations.
#[track_caller]
fn walk_check(name: &str, d: &RefDict, blk: &[u8], want: &[u8]) -> Vec<WalkOp> {
    let mut w = Collect { d, ops: Vec::new() };
    let out = walk_block_dict(blk, Some(d), &mut w).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(out == want, "{name}: output differs");
    let content = if block_type(blk) >= 2 {
        &d.content[..]
    } else {
        &[]
    };
    let all = [content, &out].concat();
    let mut pos = 0;
    for (i, op) in w.ops.iter().enumerate() {
        let p = content.len() + op.pos;
        assert_eq!(op.pos, pos, "{name}: operation {i}");
        assert!(op.off <= p, "{name}: copy {i} starts before the content");
        if let Some(num) = op.num
            && op.n > 0
        {
            assert_eq!(
                &out[op.pos..op.pos + op.n],
                &d.entries().unwrap()[num][..],
                "{name}: entry {num} at {}",
                op.pos
            );
        }
        for j in 0..op.n {
            assert!(
                op.off == 0 || all[p + j] == all[p + j - op.off],
                "{name}: copy {i} differs at byte {j}"
            );
        }
        pos += op.n;
    }
    assert_eq!(pos, out.len(), "{name}: operations end early");
    w.ops
}

/// Returns `n` bytes of random literals, pieces of the content, entries and copies, so that
/// encoders write every form.
fn dict_input(rng: &mut Rng, d: &RefDict, n: usize) -> Vec<u8> {
    let (content, entries) = (&d.content, d.entries().unwrap_or_default());
    let mut b = Vec::new();
    let mut off = 1;
    let lits = |rng: &mut Rng, b: &mut Vec<u8>, n: usize| b.extend(rng.bytes(n));
    let copy = |b: &mut Vec<u8>, off: usize, n: usize| {
        for _ in 0..n {
            b.push(b[b.len() - off]);
        }
    };
    while b.len() < n {
        match rng.intn(8) {
            0 => {
                let k = 1 + rng.intn(8);
                lits(rng, &mut b, k);
            }
            1 if content.len() > 4 => {
                let p = rng.intn(content.len() - 4);
                let end = content.len().min(p + 4 + rng.intn(100));
                b.extend_from_slice(&content[p..end]);
            }
            // The end of the content, then the start of the block: a copy from the content can
            // continue into the block.
            2 if content.len() > 8 && b.len() > 8 => {
                b.extend_from_slice(&content[content.len() - 4 - rng.intn(4)..]);
                let k = 4 + rng.intn((b.len() - 4).min(60));
                b.extend_from_within(..k);
            }
            3 | 4 if !entries.is_empty() => {
                let k = rng.intn(5);
                lits(rng, &mut b, k);
                let limit = [64, 256, 1 << 14, entries.len()][rng.intn(4)];
                b.extend_from_slice(&entries[rng.intn(limit.min(entries.len()))]);
            }
            5 | 6 if !b.is_empty() => {
                off = 1 + rng.intn(b.len());
                let k = rng.intn(5);
                lits(rng, &mut b, k);
                let m = 4 + rng.intn(60);
                copy(&mut b, off, m);
            }
            // Repeats of 26-29 bytes, alone or after a fused copy2 of 11.
            7 if b.len() >= off => {
                let k = rng.intn(4);
                lits(rng, &mut b, k);
                let m = 26 + rng.intn(15);
                copy(&mut b, off, m);
            }
            _ => {}
        }
    }
    b.truncate(n);
    b
}

/// Checks the operations that [`walk_block_dict`] reports of the blocks of the encoders of this
/// crate, and of hand-made blocks of types 4 and 5.
#[test]
#[cfg_attr(miri, ignore = "encodes at every level, no unsafe code")]
fn walk_block_dict_ops() {
    let mut rng = Rng(1);
    let content = text_data(16 << 10);
    let entries: Vec<Vec<u8>> = (0..300)
        .map(|i| format!("<entry {i}: {:x}>", rng.intn(1 << 20)).into_bytes())
        .collect();
    let d = TestDict {
        content,
        entries: Some(entries),
        ..TestDict::default()
    }
    .parse();
    let src = dict_input(&mut rng, &d, 64 << 10);
    for level in [
        Level::SuperFast,
        Level::Fastest,
        Level::Balanced,
        Level::Smallest,
        Level::Ultra,
        Level::SuperFastSimd,
        Level::FastestSimd,
        Level::BalancedSimd,
        Level::SmallestSimd,
        Level::UltraSimd,
    ] {
        let mut plain = Vec::new();
        crate::encode(&mut plain, &src, level).unwrap();
        walk_check(&format!("{level:?} without a dictionary"), &d, &plain, &src);
    }

    // Type 4, which the encoders don't write: the entries of random operations, in order.
    let (sd, _, _) = simd_test_dicts();
    for i in 0..20 {
        let mut b = SimdBuilder::new(&sd);
        let n = 1 + rng.intn(300);
        let ops = random_ops(&mut rng, n, true);
        b.chunk(i & 1, &ops);
        b.pad(4);
        let (blk, want) = b.block(4, b"end", &[]);
        let nums: Vec<usize> = ops.iter().filter_map(|op| op.entry).collect();
        let got: Vec<usize> = walk_check(&format!("type 4, {i}"), &sd, &blk, &want)
            .iter()
            .filter_map(|op| op.num)
            .collect();
        assert_eq!(got, nums, "type 4, {i}");
    }

    // Type 5 with every form of entry operation.
    let d5 = TestDict {
        content: b"0123456789abcdefghij".to_vec(),
        repeat: Some(uv(5)),
        entries: Some(test_entries(300)),
        ..TestDict::default()
    }
    .parse();
    let blk = minlz_block(
        5,
        108,
        &[
            &emit_copy1(10, 4),
            &entry_op(26, 1, ""),
            &entry_op(25, 2, "a"),
            &entry_op(25, 1, "abcd"),
            &entry_op(27, 100, "xy"),
            &entry_op(27, 3, "xyz"),
            &emit_repeat(10),
            &entry_op(28, 299, ""),
            &entry_op(26, 0, ""),
            &entry_op(28, 65535, ""),
            &entry_op(27, 16383, "q"),
        ],
    );
    let want = format!("abcd<1>a<2>abcd<1>xy<100>xyz{}<299>q", "@".repeat(74));
    let ops = walk_check("type 5", &d5, &blk, want.as_bytes());
    let lit = |pos, n| wop(pos, n, 0, None, false);
    let entry = |pos, n, num| wop(pos, n, 0, Some(num), false);
    assert_eq!(
        ops,
        [
            wop(0, 4, 10, None, false),
            entry(4, 3, 1),
            lit(7, 1),
            entry(8, 3, 2),
            lit(11, 4),
            entry(15, 3, 1),
            lit(18, 2),
            entry(20, 5, 100),
            lit(25, 3),
            entry(28, 64, 3),
            wop(92, 10, 10, None, true),
            entry(102, 5, 299),
            entry(107, 0, 0),
            entry(107, 0, 65535),
            lit(107, 1),
            entry(108, 0, 16383),
        ]
    );
}

/// Records the modes of the stream entries of SIMD blocks.
#[derive(Default)]
struct Modes {
    modes: Vec<(usize, usize)>,
}

impl SimdWalker for Modes {
    fn entry(&mut self, stream: usize, mode: usize, _: usize, _: usize, _: usize) {
        self.modes.push((stream, mode));
    }
}

impl DictWalker for Modes {
    fn simd(&mut self) -> Option<&mut dyn SimdWalker> {
        Some(self)
    }
}

/// Checks that [`DictWalker::simd`] gets the records of SIMD blocks with their modes, also those
/// that select dictionary tables, and that [`RefDict::entries`] returns the entries of the phrase
/// book.
#[test]
#[cfg_attr(miri, ignore = "dictionaries of 40000 entries, no unsafe code")]
fn walk_block_dict_simd() {
    let (d, no_phrases, _) = simd_test_dicts();
    let full = full_tables();
    let entries = test_entries(300);
    let dt = TestDict {
        content: d.content.clone(),
        entries: Some(entries.clone()),
        tables: Some(tables_section(&full)),
        ..TestDict::default()
    }
    .parse();
    assert_eq!(dt.entries(), Some(&entries[..]));
    assert_eq!(no_phrases.entries(), None);
    let mut rng = Rng(1);
    let sel = |mode: usize, k: usize, i: usize| Coding::select(mode, full[k][i].lens);
    let mut b = SimdBuilder::new(&dt);
    for i in 0..4 {
        let c = b.chunk(0, &random_ops(&mut rng, 20, true));
        for k in CHUNK_STREAMS {
            c.code[k] = sel(4 + i, k, i);
        }
    }
    b.pad(4);
    let n = b.lits.len() / 3;
    let lb = |n, i: usize| LitBlock {
        n,
        code: sel(5 + i, STREAM_LITERALS, i),
    };
    let (blk, want) = b.block(4, b"", &[lb(n, 0), lb(n, 1), lb(b.lits.len() - 2 * n, 2)]);
    // The literal section comes first, then the streams of each chunk in order.
    let mut want_modes = vec![
        (STREAM_LITERALS, 5),
        (STREAM_LITERALS, 6),
        (STREAM_LITERALS, 7),
    ];
    for c in &b.chunks {
        want_modes.extend(c.code.iter().enumerate().map(|(k, c)| (k, c.mode)));
    }
    let mut w = Modes::default();
    assert_eq!(walk_block_dict(&blk, Some(&dt), &mut w), Ok(want));
    assert_eq!(w.modes, want_modes);
    // Type 1 blocks report their records too.
    let mut plain = Vec::new();
    crate::encode(&mut plain, &d.content.repeat(30), Level::BalancedSimd).unwrap();
    let mut w = Modes::default();
    assert!(walk_block_dict(&plain, None, &mut w).is_ok());
    assert!(!w.modes.is_empty(), "type 1: no records");
    // Trailing literals past the decoded size are not reported.
    let (tail, tail_out) = build_simd(&d, 2, one_op(|_| {}));
    struct Bound(usize);
    impl DictWalker for Bound {
        fn literals(&mut self, pos: usize, n: usize) {
            assert!(pos + n <= self.0, "{n} literals at {pos}, past {}", self.0);
        }
    }
    let size = tail_out.len() - 1;
    assert!(
        walk_block_dict(&with_header(&tail, 2, size), Some(&d), &mut Bound(size)).is_err(),
        "trailing literals past the decoded size: no error"
    );
}

/// Checks the content, repeat position and tables that [`RefDict`] returns.
#[test]
#[cfg_attr(miri, ignore = "builds every table, no unsafe code")]
fn dict_parts() {
    let content = b"the parts of a dictionary".to_vec();
    let full = full_tables();
    let d = TestDict {
        content: content.clone(),
        repeat: Some(uv(5)),
        tables: Some(tables_section(&full)),
        ..TestDict::default()
    }
    .parse();
    assert_eq!((d.content(), d.repeat_position()), (&content[..], Some(5)));
    for (tables, k) in d.tables().iter().zip(TABLE_STREAMS) {
        let got: Vec<_> = tables.iter().map(|t| (t.mode, t.lens)).collect();
        let want: Vec<_> = full[k].iter().map(|c| (c.mode, c.lens.unwrap())).collect();
        assert!(got == want, "{}", SIMD_STREAMS[k].name);
    }
    // A repeat position at the last byte gives blocks the repeat offset 1, as none does.
    for (repeat, want) in [(None, None), (Some(uv(content.len() as u64 - 1)), Some(24))] {
        let d = TestDict {
            content: content.clone(),
            repeat,
            ..TestDict::default()
        }
        .parse();
        assert_eq!((d.repeat_position(), d.repeat_offset()), (want, 1));
        assert!(d.tables().iter().all(Vec::is_empty));
    }
}

/// Returns `testdata/dict_vectors.zip`, read when the tests run, as the package leaves it out.
fn vectors_zip() -> Vec<u8> {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/reference/testdata/dict_vectors.zip"
    );
    std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

/// Reads the records of `testdata/dict_vectors.zip`.
struct Vectors<'a>(&'a [u8]);

impl<'a> Vectors<'a> {
    fn byte(&mut self) -> Option<u8> {
        let (&b, rest) = self.0.split_first()?;
        self.0 = rest;
        Some(b)
    }

    fn take(&mut self, n: usize) -> &'a [u8] {
        let (b, rest) = self.0.split_at(n);
        self.0 = rest;
        b
    }

    fn uv(&mut self) -> usize {
        let (v, n) = uvarint(self.0).unwrap();
        self.0 = &self.0[n..];
        v as usize
    }

    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }

    fn bytes(&mut self) -> &'a [u8] {
        let n = self.uv();
        self.take(n)
    }

    /// Reads the result of a record with `tag`: Ok with a summary of the output, or the error.
    fn result(&mut self, tag: u8) -> Result<Vec<u64>, String> {
        if self.byte().unwrap() != 0 {
            return Err(String::from_utf8(self.bytes().to_vec()).unwrap());
        }
        if matches!(tag, b'B' | b'M') {
            return Ok(vec![self.uv() as u64, self.u64()]);
        }
        let mut s = vec![
            self.u64(),
            self.uv() as u64,
            self.u64(),
            self.uv() as u64,
            self.uv() as u64,
        ];
        s.extend([self.uv() as u64, self.u64()]);
        s.extend((0..5).map(|_| self.byte().unwrap() as u64));
        let (t, c) = (self.u64(), self.bytes());
        s.extend([t, crate::xxh3::hash(c)]);
        Ok(s)
    }
}

/// `b` with byte `pos` xored with `xor`, or truncated to `pos` if `xor` is 0.
fn changed(b: &[u8], pos: usize, xor: u8) -> Vec<u8> {
    let mut b = b.to_vec();
    if xor == 0 {
        b.truncate(pos);
    } else {
        b[pos] ^= xor;
    }
    b
}

/// What a vector records of a decoded block.
fn block_summary(out: &[u8]) -> Vec<u64> {
    vec![out.len() as u64, crate::xxh3::hash(out)]
}

/// What a vector records of a parsed dictionary.
fn dict_summary(d: &RefDict) -> Vec<u64> {
    let mut s = vec![
        d.id(),
        d.content().len() as u64,
        crate::xxh3::hash(d.content()),
        d.repeat_offset() as u64,
        d.repeat_position().map_or(0, |p| p as u64 + 1),
    ];
    match d.entries() {
        None => s.extend([0, 0]),
        Some(e) => {
            let b: Vec<u8> = e
                .iter()
                .flat_map(|x| [&[x.len() as u8][..], x].concat())
                .collect();
            s.extend([e.len() as u64 + 1, crate::xxh3::hash(&b)]);
        }
    }
    let tables = d.tables();
    s.extend(tables.iter().map(|t| t.len() as u64));
    let t: Vec<u8> = tables
        .iter()
        .flatten()
        .flat_map(|t| [&[t.mode as u8][..], &t.lens].concat())
        .collect();
    s.extend([
        crate::xxh3::hash(&t),
        crate::xxh3::hash(d.comment().as_bytes()),
    ]);
    s
}

/// Parses and decodes the vectors of Go's reference (`internal/reference` at 9a8a7ce), which a
/// throwaway Go test wrote with the helpers of Go's `dict_test.go`: 7 dictionaries, two of them
/// built by Go's `BuildDicts`, each with changed copies, and 181 blocks of types 0-5, each with
/// changed copies. The blocks come from Go's reference encoder (types 3 and 5), from the block
/// builder of Go's tests (types 2 and 4, every chunk flag, every dictionary table) and from Go's
/// encoders at every level (types 0-3 and 5). A changed copy has a byte xored or is truncated, and a
/// changed dictionary gets the ID of its new bytes. Go's result, the output or the error message,
/// must be the reference's.
#[test]
#[cfg_attr(miri, ignore = "thousands of reference decodes, no unsafe code")]
fn go_reference_vectors() {
    let z = crate::unzip::unzip(&vectors_zip());
    let mut r = Vectors(&z[0].1);
    let (mut dicts, mut block, mut block_dict, mut pdict) = (Vec::new(), &[][..], None, &[][..]);
    let (mut n, mut errs, mut diffs) = (0, 0, Vec::new());
    while let Some(tag) = r.byte() {
        let (name, got) = match tag {
            // The last P dictionary is the dictionary of the blocks that follow.
            b'D' => {
                dicts.push(parse_dict(pdict).unwrap());
                continue;
            }
            b'B' | b'M' => {
                if tag == b'B' {
                    block_dict = r.uv().checked_sub(1);
                    block = r.bytes();
                }
                let blk = if tag == b'B' {
                    block.to_vec()
                } else {
                    let pos = r.uv();
                    changed(block, pos, r.byte().unwrap())
                };
                let got = decode_block_dict(&blk, block_dict.map(|i| &dicts[i]));
                (format!("block {blk:x?}"), got.map(|o| block_summary(&o)))
            }
            b'P' | b'Q' => {
                let dict = if tag == b'P' {
                    pdict = r.bytes();
                    pdict.to_vec()
                } else {
                    let pos = r.uv();
                    with_id(&[&changed(&pdict[8..], pos, r.byte().unwrap())])
                };
                let got = parse_dict(&dict);
                (
                    format!("dictionary {dict:x?}"),
                    got.map(|d| dict_summary(&d)),
                )
            }
            t => panic!("record {t}"),
        };
        let want = r.result(tag);
        n += 1;
        errs += usize::from(want.is_err());
        if got != want {
            diffs.push(format!("{name}:\n  got  {got:?}\n  want {want:?}"));
        }
    }
    assert!(
        diffs.is_empty(),
        "{} of {n} vectors differ:\n{}",
        diffs.len(),
        diffs[..diffs.len().min(10)].join("\n")
    );
    assert!(n > 4500 && errs > 2000, "{n} vectors, {errs} errors");
}

/// Seeds of `dict_parse` and `dict_decode` from the vectors: their dictionaries, unchanged and
/// changed, and their unchanged blocks that use a dictionary, with it in the input.
fn vector_seeds() -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let z = crate::unzip::unzip(&vectors_zip());
    let mut r = Vectors(&z[0].1);
    let (mut dicts, mut blocks, mut used, mut pdict) =
        (Vec::new(), Vec::new(), Vec::new(), &[][..]);
    while let Some(tag) = r.byte() {
        match tag {
            b'D' => {
                used.push(pdict);
                continue;
            }
            b'P' => {
                pdict = r.bytes();
                dicts.push(pdict.to_vec());
            }
            b'Q' => {
                let pos = r.uv();
                dicts.push(with_id(&[&changed(&pdict[8..], pos, r.byte().unwrap())]));
            }
            b'B' => {
                let d = r.uv().checked_sub(1);
                let block = r.bytes();
                if let Some(i) = d {
                    let n = (used[i].len() as u32).to_le_bytes();
                    blocks.push([&[0x80][..], &n[..3], used[i], block].concat());
                }
            }
            // The fuzzers change blocks themselves.
            b'M' => {
                r.uv();
                r.byte();
            }
            t => panic!("record {t}"),
        }
        let _ = r.result(tag);
    }
    (dicts, blocks)
}

/// Seeds of the fuzz targets `dict_parse` and `dict_decode`, in their input formats (see
/// `fuzz/fuzz_targets/dict_*.rs`): the dictionaries Go's `FuzzParseDict` adds, those of
/// `tests/fixtures/dict.zip` with its blocks, and those of the vectors, unchanged and changed,
/// with their blocks.
#[test]
#[ignore = "writes fuzz/corpus, see fuzz/RUNBOOK.md §1"]
fn write_fuzz_seeds() {
    let content = b"dictionary content ".repeat(50);
    let compressed = encode_level(&content, Level::Balanced, 0);
    let book = sized(&stored(&phrase_book(&["one", "", "three"])));
    let comment = encode_level("a comment, é\n".repeat(20).as_bytes(), Level::Balanced, 0);
    let mut dicts = vec![
        with_id(&[&[0, 0]]),
        with_id(&[&[1, 3], &stored(&content)]),
        with_id(&[&[5, 9], &book, &compressed]),
        with_id(&[&[4], &book, &[0]]),
        with_id(&[&[8], &sized(&[0]), &[0]]),
        // 00 00 is not the empty block, which is 00 alone (SPEC.md 1.1).
        with_id(&[&[8], &sized(&[0, 0]), &[0]]),
        // A content block whose size varint overflows 64 bits in its 10th byte.
        with_id(&[&[0, 0], &[0x80; 9], &[0x30, 0x30]]),
        with_id(&[&[9], &sized(&stored(b"comment")), &[3], &stored(&content)]),
        with_id(&[&[13], &sized(&comment), &[9], &book, &compressed]),
    ];

    // dict_decode numbers the dictionaries of the fixtures in the order of the zip.
    let files = crate::unzip::dict_fixtures();
    let fixed: Vec<(&str, &[u8])> = files
        .iter()
        .filter_map(|(n, b)| Some((n.strip_prefix("dicts/")?.strip_suffix(".mzd")?, &b[..])))
        .collect();
    assert!(fixed.len() <= 0x80, "{} dictionaries", fixed.len());
    let file = |name: &str| &files.iter().find(|(n, _)| n == name).unwrap().1;
    let manifest = std::str::from_utf8(file("manifest.txt")).unwrap();
    let mut blocks: Vec<Vec<u8>> = manifest
        .lines()
        .filter_map(|l| {
            let &["block", dict, _, _, _, f] = &l.split_whitespace().collect::<Vec<_>>()[..] else {
                return None;
            };
            let i = fixed.iter().position(|&(n, _)| n == dict).unwrap();
            Some([&[i as u8][..], file(f)].concat())
        })
        .collect();
    dicts.extend(fixed.iter().map(|&(_, d)| d.to_vec()));

    let (vdicts, vblocks) = vector_seeds();
    dicts.extend(vdicts);
    blocks.extend(vblocks);
    crate::fuzz_seeds::save("dict_parse", dicts);
    crate::fuzz_seeds::save("dict_decode", blocks);
}
