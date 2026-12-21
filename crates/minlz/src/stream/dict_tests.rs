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

//! Streams with dictionaries (`SPEC_DICT.md` 3.1-3.3, A.3): the writers, the readers and the
//! stream rules, ported from Go's `reader_test.go` and `writer_test.go`.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::crc::masked_crc32c;
use super::format::{
    CHECKSUM_SIZE, CHUNK_HEADER_SIZE, CHUNK_TYPE_DICT, CHUNK_TYPE_DICT_ID, CHUNK_TYPE_EOF,
    CHUNK_TYPE_MINLZ_COMPRESSED_DATA, CHUNK_TYPE_MINLZ_SIMD, CHUNK_TYPE_PADDING,
    CHUNK_TYPE_REMOTE_BLOCK_REF, CHUNK_TYPE_SEARCH_INFO, CHUNK_TYPE_STREAM_IDENTIFIER,
    CHUNK_TYPE_UNCOMPRESSED_DATA, SIMD_HASH_SIZE, get_uvarint, make_dict_stream_header,
    make_stream_header, put_uvarint, read_chunk_len,
};
use super::{
    Error, MIN_USER_NON_SKIPPABLE_CHUNK, MtWriterBuilder, Reader, ReaderBuilder, WriterBuilder,
    append_decompressed,
};
use crate::Error as BlockError;
use crate::block::{self, Level};
use crate::dict::{Dict, IdDisplay};
use crate::index::{CHUNK_TYPE_INDEX_DICT, Index};
use crate::xxh3;

const LEVELS: [Option<Level>; 14] = [
    None,
    Some(Level::SuperFast),
    Some(Level::Fastest),
    Some(Level::Balanced),
    Some(Level::Smallest),
    Some(Level::Ultra),
    Some(Level::SuperFastSimd),
    Some(Level::FastestSimd),
    Some(Level::BalancedSimd),
    Some(Level::SmallestSimd),
    Some(Level::UltraSimd),
    Some(Level::SuperFastSimdDelta),
    Some(Level::FastestSimdDelta),
    Some(Level::BalancedSimdDelta),
];

// -------------------- data and fixtures --------------------

/// Log-like records with a small vocabulary (Go `testDictRecords`), which a dictionary of other
/// records helps compress.
pub(super) fn records(seed: u64, n: usize) -> Vec<u8> {
    const WORDS: [&str; 12] = [
        "GET",
        "PUT",
        "/api/v1/objects",
        "/health",
        "200",
        "404",
        "minio",
        "bucket",
        "user=",
        "duration_ms=",
        "region=us-east-1",
        "trace=",
    ];
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut b = Vec::with_capacity(n + 64);
    while b.len() < n {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let w = |i: u64| WORDS[(x >> i) as usize % WORDS.len()];
        b.extend_from_slice(
            format!(
                "{{\"t\":{},\"op\":\"{}\",\"k\":\"{} {}\",\"v\":{}}}\n",
                x % 100_000,
                w(3),
                w(9),
                w(17),
                x >> 50
            )
            .as_bytes(),
        );
    }
    b.truncate(n);
    b
}

pub(super) fn random(seed: u64, n: usize) -> Vec<u8> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

/// The dictionaries, inputs and blocks of `tests/fixtures/dict.zip`, written by Go.
pub(super) struct Fixtures {
    pub(super) files: HashMap<String, Vec<u8>>,
    blocks: Vec<(String, String, Vec<u8>)>,
}

impl Fixtures {
    pub(super) fn load() -> Fixtures {
        let files: HashMap<String, Vec<u8>> = crate::unzip::dict_fixtures().into_iter().collect();
        let manifest = String::from_utf8(files["manifest.txt"].clone()).unwrap();
        let blocks = manifest
            .lines()
            .filter_map(|l| l.strip_prefix("block "))
            .map(|l| {
                let f: Vec<&str> = l.split_whitespace().collect();
                (f[0].to_string(), f[1].to_string(), files[f[4]].clone())
            })
            .collect();
        Fixtures { files, blocks }
    }

    pub(super) fn dict(&self, name: &str) -> Dict {
        Dict::parse(&self.files[&format!("dicts/{name}.mzd")]).unwrap()
    }

    /// A Go block of type `typ` with the dictionary `dict`, of the largest input of at most `max`
    /// bytes, with its input.
    pub(super) fn block(&self, dict: &str, typ: u8, max: usize) -> (&[u8], &[u8]) {
        self.blocks
            .iter()
            .map(|(d, input, b)| (d, &self.files[&format!("inputs/{input}")][..], b))
            .filter(|&(d, input, b)| d == dict && block_type(b) == typ && input.len() <= max)
            .max_by_key(|&(_, input, _)| input.len())
            .map(|(_, input, b)| (&b[..], input))
            .unwrap_or_else(|| panic!("no block of type {typ} with {dict}"))
    }
}

/// The type of `block`, which starts with its indicator byte.
fn block_type(block: &[u8]) -> u8 {
    get_uvarint(&block[1..]).map_or(0, |(v, _)| (v >> 24) as u8)
}

// -------------------- chunks --------------------

pub(super) fn chunk(typ: u8, data: &[u8]) -> Vec<u8> {
    let mut c = vec![
        typ,
        data.len() as u8,
        (data.len() >> 8) as u8,
        (data.len() >> 16) as u8,
    ];
    c.extend_from_slice(data);
    c
}

/// The chunk of type `typ` with `check`, then `block` without its indicator byte (Go
/// `testDictChunk`).
pub(super) fn block_chunk_as(typ: u8, check: &[u8], block: &[u8]) -> Vec<u8> {
    chunk(typ, &[check, &block[1..]].concat())
}

/// The chunk of `block`, the encoded form of `src`: 0x10 for SIMD blocks, else 0x02 (Go
/// `testDictBlockChunk`).
pub(super) fn block_chunk(src: &[u8], block: &[u8]) -> Vec<u8> {
    if matches!(block_type(block), 1 | 2 | 4) {
        return block_chunk_as(CHUNK_TYPE_MINLZ_SIMD, &xxh3::hash(src).to_le_bytes(), block);
    }
    let crc = masked_crc32c(src).to_le_bytes();
    block_chunk_as(CHUNK_TYPE_MINLZ_COMPRESSED_DATA, &crc, block)
}

pub(super) fn uncompressed_chunk(src: &[u8]) -> Vec<u8> {
    chunk(
        CHUNK_TYPE_UNCOMPRESSED_DATA,
        &[&masked_crc32c(src).to_le_bytes()[..], src].concat(),
    )
}

pub(super) fn eof(n: usize) -> Vec<u8> {
    let mut v = [0; 10];
    let k = put_uvarint(&mut v, n as u64);
    chunk(CHUNK_TYPE_EOF, &v[..k])
}

pub(super) fn dict_chunk(d: &Dict) -> Vec<u8> {
    chunk(CHUNK_TYPE_DICT, d.as_bytes())
}

pub(super) fn id_chunk(d: &Dict) -> Vec<u8> {
    chunk(CHUNK_TYPE_DICT_ID, &d.id().to_le_bytes())
}

/// A 0x47 chunk with one reference (Go `appendRemoteBlockRef`).
pub(super) fn remote_ref(offset: u64, size: u64) -> Vec<u8> {
    let mut b = [0; 20];
    let n = put_uvarint(&mut b, offset);
    let n = n + put_uvarint(&mut b[n..], size);
    chunk(CHUNK_TYPE_REMOTE_BLOCK_REF, &b[..n])
}

/// The decoded sizes of the data chunks of `stream`, and the chunk types.
fn chunks(stream: &[u8]) -> Vec<(u8, usize)> {
    let mut out = Vec::new();
    let mut b = stream;
    while b.len() >= CHUNK_HEADER_SIZE {
        let n = read_chunk_len(&b[1..]);
        let data = &b[CHUNK_HEADER_SIZE..CHUNK_HEADER_SIZE + n];
        let size = match b[0] {
            CHUNK_TYPE_UNCOMPRESSED_DATA => n - CHECKSUM_SIZE,
            CHUNK_TYPE_MINLZ_COMPRESSED_DATA => {
                get_uvarint(&data[CHECKSUM_SIZE..]).unwrap().0 as usize
            }
            CHUNK_TYPE_MINLZ_SIMD => get_uvarint(&data[SIMD_HASH_SIZE..]).unwrap().0 as usize,
            _ => 0,
        };
        out.push((b[0], size & ((1 << 24) - 1)));
        b = &b[CHUNK_HEADER_SIZE + n..];
    }
    assert!(b.is_empty(), "{} bytes after the last chunk", b.len());
    out
}

// -------------------- reading --------------------

pub(super) fn reader<'a>(stream: &'a [u8], dicts: &[Dict]) -> Reader<&'a [u8]> {
    ReaderBuilder::new()
        .dicts(dicts.iter().cloned())
        .build(stream)
        .unwrap()
}

/// Checks that `stream` decodes to `want` with `dicts` from the application: with Read,
/// decode_concurrent, append_decompressed, append_to, and skips past blocks they don't decode
/// (Go `testDictRead`).
fn check_read(name: &str, stream: &[u8], want: &[u8], dicts: &[Dict]) {
    let mut got = Vec::new();
    let res = reader(stream, dicts).read_to_end(&mut got);
    res.unwrap_or_else(|e| panic!("{name}: Read: {e}"));
    assert!(
        got == want,
        "{name}: Read: {} bytes of {}",
        got.len(),
        want.len()
    );
    for threads in [1, 4] {
        let mut got = Vec::new();
        let res = reader(stream, dicts).decode_concurrent(&mut got, threads);
        res.unwrap_or_else(|e| panic!("{name}: decode_concurrent({threads}): {e}"));
        assert!(got == want, "{name}: decode_concurrent({threads})");
    }
    let mut got = Vec::new();
    let b = ReaderBuilder::new().dicts(dicts.iter().cloned());
    append_decompressed(&mut got, stream, None, 4, b)
        .unwrap_or_else(|e| panic!("{name}: append_decompressed: {e}"));
    assert!(got == want, "{name}: append_decompressed");
    // After reset, append_to decodes SIMD blocks with a dictionary in the buffers it kept.
    let mut r = reader(stream, dicts);
    for api in ["append_to", "append_to after reset"] {
        r.reset(stream);
        let mut got = Vec::new();
        r.append_to(&mut got, None, 4)
            .unwrap_or_else(|e| panic!("{name}: {api}: {e}"));
        assert!(got == want, "{name}: {api}");
    }
    for off in [want.len() / 3, want.len().saturating_sub(1)] {
        let mut r = reader(stream, dicts);
        r.skip(off as u64)
            .unwrap_or_else(|e| panic!("{name}: skip({off}): {e}"));
        let mut rest = Vec::new();
        r.read_to_end(&mut rest)
            .unwrap_or_else(|e| panic!("{name}: read after skip({off}): {e}"));
        assert!(rest == want[off..], "{name}: skip({off})");
    }
}

pub(super) fn stream_err(e: &io::Error) -> Option<&Error> {
    e.get_ref().and_then(|i| i.downcast_ref::<Error>())
}

pub(super) fn is_corrupt(e: &io::Error) -> bool {
    matches!(
        stream_err(e),
        Some(Error::Corrupt | Error::Block(BlockError::Corrupt(_)))
    )
}

fn is_too_large(e: &io::Error) -> bool {
    matches!(stream_err(e), Some(Error::TooLarge))
}

fn is_dict_too_large(e: &io::Error) -> bool {
    matches!(stream_err(e), Some(Error::DictTooLarge))
}

pub(super) fn is_missing(e: &io::Error, id: u64) -> bool {
    e.kind() == io::ErrorKind::NotFound
        && matches!(stream_err(e), Some(&Error::DictMissing(m)) if m == id)
}

/// Checks that Read, decode_concurrent, append_to, append_decompressed and Skip of `stream` fail
/// as `want` says, with readers of `builder` (Go `testDictErr`). Skips don't decode the blocks
/// they skip, but check the chunks.
pub(super) fn check_err(
    name: &str,
    stream: &[u8],
    want: impl Fn(&io::Error) -> bool,
    builder: impl Fn() -> ReaderBuilder,
) {
    let r = || builder().build(stream).unwrap();
    for (api, res) in [
        ("Read", r().read_to_end(&mut Vec::new()).map(drop)),
        (
            "decode_concurrent",
            r().decode_concurrent(io::sink(), 2).map(drop),
        ),
        ("append_to", r().append_to(&mut Vec::new(), None, 2)),
        (
            "append_decompressed",
            append_decompressed(&mut Vec::new(), stream, None, 2, builder()),
        ),
        ("skip", r().skip(1 << 40)),
    ] {
        match res {
            Err(e) => assert!(want(&e), "{name}, {api}: wrong error {e}"),
            Ok(()) => panic!("{name}, {api}: no error"),
        }
    }
}

// -------------------- writing --------------------

/// How a test writes a stream: with `Writer` (`conc` 0) or `MtWriter`, by `method`: 0 in small
/// writes, 1 in one write, 2 with flush_on_write (Writer) or encode_buffer (MtWriter).
#[derive(Clone)]
pub(super) struct Cfg {
    pub(super) level: Option<Level>,
    pub(super) block_size: usize,
    pub(super) dict: Option<Dict>,
    pub(super) by_id: bool,
    pub(super) conc: usize,
    pub(super) method: usize,
}

impl Cfg {
    pub(super) fn new(dict: &Dict, block_size: usize) -> Cfg {
        Cfg {
            level: Some(Level::Balanced),
            block_size,
            dict: Some(dict.clone()),
            by_id: false,
            conc: 0,
            method: 1,
        }
    }

    pub(super) fn write(&self, data: &[u8]) -> Vec<u8> {
        if self.conc == 0 {
            let mut b = WriterBuilder::new().block_size(self.block_size);
            b = match self.level {
                Some(l) => b.level(l),
                None => b.uncompressed(),
            };
            if let Some(d) = &self.dict {
                b = if self.by_id {
                    b.dict_by_id(d.clone())
                } else {
                    b.dict(d.clone())
                };
            }
            if self.method == 2 {
                b = b.flush_on_write();
            }
            let mut w = b.build(Vec::new()).unwrap();
            write_by(&mut w, data, self.method);
            w.flush().unwrap();
            assert_eq!(w.written().uncompressed, data.len() as u64);
            return w.finish().unwrap();
        }
        let mut b = MtWriterBuilder::new()
            .block_size(self.block_size)
            .concurrency(self.conc);
        b = match self.level {
            Some(l) => b.level(l),
            None => b.uncompressed(),
        };
        if let Some(d) = &self.dict {
            b = if self.by_id {
                b.dict_by_id(d.clone())
            } else {
                b.dict(d.clone())
            };
        }
        let mut w = b.build(Vec::new()).unwrap();
        if self.method == 2 {
            w.encode_buffer(data).unwrap();
        } else {
            write_by(&mut w, data, self.method);
        }
        w.flush().unwrap();
        assert_eq!(w.written().uncompressed, data.len() as u64);
        w.finish().unwrap()
    }
}

fn write_by(w: &mut impl Write, data: &[u8], method: usize) {
    match method {
        // Odd sizes fill the input buffer across writes.
        0 => data.chunks(10007).for_each(|c| w.write_all(c).unwrap()),
        2 => data.chunks(3000).for_each(|c| w.write_all(c).unwrap()),
        _ => w.write_all(data).unwrap(),
    }
}

// -------------------- tests --------------------

/// `SPEC_DICT.md` A.3: readers take dictionary chunks only right after an identifier with the
/// dictionary flag, and blocks of types 2-5 only in streams with a dictionary that they fit after,
/// in chunks of their kind (Go `TestReaderDictChunks`).
#[test]
#[cfg_attr(miri, ignore = "reads the fixture zip")]
fn dict_chunks() {
    let fx = Fixtures::load();
    let d = fx.dict("c4k");
    let (t3, src) = fx.block("c4k", 3, 16 << 10);
    let (t2, src2) = fx.block("c4k", 2, 16 << 10);
    let (t5, src5) = fx.block("L2", 5, 16 << 10);
    let hdr = make_dict_stream_header(64 << 10, true).to_vec();
    let plain = make_stream_header(64 << 10, true).to_vec();
    let (dc, idc) = (dict_chunk(&d), id_chunk(&d));
    let (c3, c2) = (block_chunk(src, t3), block_chunk(src2, t2));

    // Valid with each dictionary chunk.
    for (i, dch) in [&dc, &idc].into_iter().enumerate() {
        for (c, s) in [(&c3, src), (&c2, src2)] {
            let stream = [&hdr[..], dch, c, &eof(s.len())].concat();
            check_read(&format!("valid {i}"), &stream, s, std::slice::from_ref(&d));
        }
    }
    let eof3 = eof(src.len());
    let mut bad_id = dc.clone();
    bad_id[CHUNK_HEADER_SIZE] ^= 1;
    // A dictionary of 40 KiB of content, which max_dict_size 32 KiB refuses.
    let big = Dict::from_content(&random(1, 40 << 10), None).unwrap();
    // What a sidecar has in place of the dictionary chunk, and a block that needs no dictionary.
    let info = chunk(CHUNK_TYPE_SEARCH_INFO, b"search info");
    let rf = remote_ref(hdr.len() as u64, 64 << 10);
    let unc = uncompressed_chunk(src);
    let zero_t3 = block_chunk_as(
        CHUNK_TYPE_MINLZ_COMPRESSED_DATA,
        &[0; 4],
        &[0, 0x80, 0x80, 0x80, 0x18],
    );
    let corrupt: &[(&str, Vec<u8>)] = &[
        // An identifier with the dictionary flag not directly followed by a dictionary chunk, or
        // a 0x44 or 0x47 chunk; a dictionary chunk anywhere else.
        ("flag without chunk", [&hdr[..], &c3, &eof3].concat()),
        ("chunk without flag", [&plain[..], &dc, &c3, &eof3].concat()),
        (
            "padding first",
            [&hdr[..], &chunk(CHUNK_TYPE_PADDING, &[]), &dc, &c3, &eof3].concat(),
        ),
        ("two chunks", [&hdr[..], &dc, &idc, &c3, &eof3].concat()),
        (
            "chunk after a block",
            [&hdr[..], &dc, &c3, &dc, &eof3].concat(),
        ),
        (
            "chunk before the id",
            [&dc[..], &hdr, &dc, &c3, &eof3].concat(),
        ),
        ("flag then EOF", [&hdr[..], &eof(0)].concat()),
        ("flag then end", hdr.clone()),
        // After a sidecar's identifier: a chunk other than 0x44, or the end, before the first
        // 0x47 chunk; a first 0x47 chunk without the reference to the dictionary chunk; after
        // it, a non-skippable chunk other than an EOF chunk.
        ("sidecar reference", [&hdr[..], &rf, &unc, &eof3].concat()),
        (
            "search info, a block",
            [&hdr[..], &info, &unc, &eof3].concat(),
        ),
        (
            "chunk after reference",
            [&hdr[..], &rf, &dc, &c3, &eof3].concat(),
        ),
        (
            "search info first",
            [&hdr[..], &info, &dc, &c3, &eof3].concat(),
        ),
        (
            "search info, chunk",
            [&hdr[..], &info, &dc, &eof(0)].concat(),
        ),
        (
            "reference to a block",
            [
                &hdr[..],
                &remote_ref(hdr.len() as u64, (64 << 10) - 1),
                &eof(0),
            ]
            .concat(),
        ),
        (
            "reference cut",
            [
                &hdr[..],
                &chunk(CHUNK_TYPE_REMOTE_BLOCK_REF, &[5, 0x80]),
                &eof(0),
            ]
            .concat(),
        ),
        ("search info, EOF", [&hdr[..], &info, &eof(0)].concat()),
        // A 0x21 chunk without a valid dictionary, a 0x22 chunk whose length is not 8.
        (
            "short ID",
            [&hdr[..], &chunk(CHUNK_TYPE_DICT_ID, &[0; 7]), &c3, &eof3].concat(),
        ),
        ("bad ID", [&hdr[..], &bad_id, &c3, &eof3].concat()),
        // A block of type 2-5 in a stream without a dictionary, a block of type 2 or 4 in a chunk
        // other than 0x10, a block of type 3 or 5 in one other than 0x02 or 0x03.
        ("type 3 without dict", [&plain[..], &c3, &eof3].concat()),
        ("type 2 without dict", [&plain[..], &c2, &eof3].concat()),
        (
            "type 3 in 0x10",
            [
                &hdr[..],
                &dc,
                &block_chunk_as(CHUNK_TYPE_MINLZ_SIMD, &[0; 8], t3),
                &eof3,
            ]
            .concat(),
        ),
        (
            "type 2 in 0x02",
            [
                &hdr[..],
                &dc,
                &block_chunk_as(CHUNK_TYPE_MINLZ_COMPRESSED_DATA, &[0; 4], t2),
                &eof3,
            ]
            .concat(),
        ),
        // `SPEC_DICT.md` A.2 in streams: a block of type 4 or 5 whose dictionary has no phrase
        // book, a decoded size of 0.
        (
            "type 5 without phrases",
            [&hdr[..], &dc, &block_chunk(src5, t5), &eof(src5.len())].concat(),
        ),
        (
            "type 3 of 0 bytes",
            [&hdr[..], &dc, &zero_t3, &c3, &eof3].concat(),
        ),
        (
            "type 0 of 0 bytes",
            [
                &hdr[..],
                &dc,
                &block_chunk_as(CHUNK_TYPE_MINLZ_COMPRESSED_DATA, &[0; 4], &[0, 0]),
                &c3,
                &eof3,
            ]
            .concat(),
        ),
    ];
    for (name, stream) in corrupt {
        check_err(name, stream, is_corrupt, || {
            ReaderBuilder::new().dicts([d.clone()])
        });
    }
    // A non-skippable user chunk after the reference, also with a callback for it.
    let user = chunk(MIN_USER_NON_SKIPPABLE_CHUNK, &[]);
    let after_ref = [&hdr[..], &rf, &user, &eof(0)].concat();
    check_err("user chunk after reference", &after_ref, is_corrupt, || {
        ReaderBuilder::new()
            .dicts([d.clone()])
            .user_chunk_callback(MIN_USER_NON_SKIPPABLE_CHUNK, |_, _| Ok(()))
    });
    // The reader's limit on embedded dictionaries.
    let too_large = [&hdr[..], &dict_chunk(&big), &c3, &eof3].concat();
    check_err("too large", &too_large, is_dict_too_large, || {
        ReaderBuilder::new().max_dict_size(32 << 10)
    });
    check_read(
        "large enough",
        &[&hdr[..], &dict_chunk(&big), &eof(0)].concat(),
        &[],
        &[],
    );

    // Sidecars read on their own, with more 0x44 chunks, and 0x44 and 0x47 chunks after the
    // reference; decoders check only its first reference, a zero delta after it is for searchers.
    let mut ref_more = rf.clone();
    ref_more.extend_from_slice(&[0, 0]);
    ref_more[1] += 2;
    for s in [
        [&hdr[..], &rf, &eof(0)].concat(),
        [&hdr[..], &ref_more, &eof(0)].concat(),
        [&hdr[..], &info, &info, &rf, &info, &rf, &eof(0)].concat(),
    ] {
        check_read("sidecar", &s, &[], &[]);
    }
}

/// `SPEC_DICT.md` 3.3: the content plus the decoded size of a block of type 2-5 must not exceed the
/// maximum block size of the identifier; blocks of types 0 and 1 and uncompressed chunks may have
/// that size, and the blocks that use the dictionary after them copy the content back in front
/// (Go `TestReaderDictBlockSize`).
#[test]
#[cfg_attr(miri, ignore = "reads the fixture zip")]
fn dict_block_size() {
    let fx = Fixtures::load();
    let d = fx.dict("c4k");
    let (t3, src3) = fx.block("c4k", 3, 16 << 10);
    let (t2, src2) = fx.block("c4k", 2, 16 << 10);
    let max = 32 << 10;
    assert!(d.content_size() + src3.len().max(src2.len()) <= max);
    let full = records(2, max);
    let mut chunks_out = Vec::new();
    let mut want = Vec::new();
    let mut add = |c: Vec<u8>, src: &[u8]| {
        chunks_out.extend_from_slice(&c);
        want.extend_from_slice(src);
    };
    add(block_chunk(src3, t3), src3);
    for level in [Level::Fastest, Level::FastestSimd] {
        // Blocks of the maximum block size can't follow the content, so the content must be copied
        // back for the next block.
        let mut b = Vec::new();
        block::encode(&mut b, &full, level).unwrap();
        add(block_chunk(&full, &b), &full);
        add(block_chunk(src3, t3), src3);
        add(block_chunk(src2, t2), src2);
    }
    add(uncompressed_chunk(&full), &full);
    add(block_chunk(src2, t2), src2);
    let hdr = make_dict_stream_header(max, true);
    let stream = [&hdr[..], &dict_chunk(&d), &chunks_out, &eof(want.len())].concat();
    check_read("sizes", &stream, &want, &[]);
    // Small reads of the blocks, which decode in the reader's buffer.
    let mut r = reader(&stream, &[]);
    let (mut got, mut p) = (Vec::new(), [0; 100]);
    loop {
        match r.read(&mut p).unwrap() {
            0 => break,
            n => got.extend_from_slice(&p[..n]),
        }
    }
    assert!(got == want, "small reads");

    // One byte more than the content and the block fit is too large: a stream of 16 KiB blocks.
    let hdr = make_dict_stream_header(16 << 10, true);
    for (t, src) in [(t3, src3), (t2, src2)] {
        assert!(d.content_size() + src.len() > 16 << 10);
        let s = [
            &hdr[..],
            &dict_chunk(&d),
            &block_chunk(src, t),
            &eof(src.len()),
        ]
        .concat();
        check_err("too large", &s, is_too_large, ReaderBuilder::new);
    }
}

/// `SPEC_DICT.md` 3.2: a 0x22 chunk resolves to the application's dictionary, from `dicts` or the
/// resolver, also when an earlier stream of the file embeds it; without one the reader stops at
/// the chunk with `DictMissing` (Go `TestReaderDicts`, `TestReaderIndependentStreams`).
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn dict_missing() {
    let dicts: Vec<Dict> = (0..5)
        .map(|i| Dict::from_content(&records(10 + i, 4 << 10), None).unwrap())
        .collect();
    let stream = |seed: u64, d: Option<&Dict>, by_id: bool| {
        let data = records(seed, 20 << 10);
        let mut c = Cfg::new(&dicts[0], 8 << 10);
        (c.dict, c.by_id) = (d.cloned(), by_id);
        (c.write(&data), data)
    };
    // Streams with other dictionaries and none, and one that names a dictionary that a stream
    // before embeds, which needs the application's.
    let parts = [
        stream(0, Some(&dicts[0]), false),
        stream(1, None, false),
        stream(2, Some(&dicts[1]), false),
        stream(3, Some(&dicts[0]), true),
    ];
    let s: Vec<u8> = parts.iter().flat_map(|p| p.0.clone()).collect();
    let want: Vec<u8> = parts.iter().flat_map(|p| p.1.clone()).collect();
    let id0 = dicts[0].id();
    check_err(
        "embedded before",
        &s,
        |e| is_missing(e, id0),
        ReaderBuilder::new,
    );
    check_read("embedded before", &s, &want, &dicts[..1]);
    // The reader stops at the 0x22 chunk, after the output of the streams before it.
    let mut got = Vec::new();
    let e = reader(&s, &[]).read_to_end(&mut got).unwrap_err();
    assert!(is_missing(&e, id0) && got == want[..60 << 10], "{e}");
    assert_eq!(
        e.to_string(),
        format!("minlz: dictionary {} missing", IdDisplay(id0))
    );
    let mut got = Vec::new();
    let e = reader(&s, &[]).decode_concurrent(&mut got, 3).unwrap_err();
    assert!(is_missing(&e, id0) && got == want[..60 << 10], "{e}");
    // The error sticks, and stays a missing dictionary.
    let mut r = reader(&s, &[]);
    let _ = r.read_to_end(&mut Vec::new());
    let e = r.read(&mut [0; 1]).unwrap_err();
    assert!(is_missing(&e, id0), "{e}");

    // The application's dictionaries: dicts, then the resolver.
    let (s, want) = stream(5, Some(&dicts[3]), true);
    let id3 = dicts[3].id();
    let all = Arc::new(dicts.clone());
    let calls = Arc::new(AtomicUsize::new(0));
    let resolver = |all: Arc<Vec<Dict>>, calls: Arc<AtomicUsize>| {
        move |id: u64| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok::<_, io::Error>(all.iter().find(|d| d.id() == id).cloned())
        }
    };
    let mut got = Vec::new();
    ReaderBuilder::new()
        .dict_resolver(resolver(all.clone(), calls.clone()))
        .build(&s[..])
        .unwrap()
        .read_to_end(&mut got)
        .unwrap();
    assert!(
        got == want && calls.load(Ordering::Relaxed) == 1,
        "resolver"
    );
    // The reader keeps what the resolver gives, so streams that name the same dictionary call it
    // once.
    let twice = [&s[..], &s[..]].concat();
    for concurrent in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut r = ReaderBuilder::new()
            .dict_resolver(resolver(all.clone(), calls.clone()))
            .build(&twice[..])
            .unwrap();
        let mut got = Vec::new();
        if concurrent {
            r.decode_concurrent(&mut got, 3).unwrap();
        } else {
            r.read_to_end(&mut got).unwrap();
        }
        assert!(
            got == [&want[..], &want[..]].concat() && calls.load(Ordering::Relaxed) == 1,
            "resolver once, concurrent {concurrent}"
        );
    }
    // It keeps the last 8: a ninth evicts the first.
    let many: Vec<Dict> = (0..9)
        .map(|i| Dict::from_content(&records(100 + i, 1 << 10), None).unwrap())
        .collect();
    let file: Vec<u8> = many
        .iter()
        .chain([&many[0], &many[8]])
        .flat_map(|d| stream(8, Some(d), true).0)
        .collect();
    let calls = Arc::new(AtomicUsize::new(0));
    ReaderBuilder::new()
        .dict_resolver(resolver(Arc::new(many.clone()), calls.clone()))
        .build(&file[..])
        .unwrap()
        .read_to_end(&mut Vec::new())
        .unwrap();
    assert_eq!(
        calls.load(Ordering::Relaxed),
        10,
        "resolver calls with 9 dictionaries"
    );
    check_err(
        "resolver none",
        &s,
        |e| is_missing(e, id3),
        || ReaderBuilder::new().dict_resolver(|_| Ok(None)),
    );
    check_err(
        "resolver error",
        &s,
        |e| e.to_string() == "resolver failed",
        || ReaderBuilder::new().dict_resolver(|_| Err(io::Error::other("resolver failed"))),
    );
    let d4 = dicts[4].clone();
    check_err(
        "resolver wrong ID",
        &s,
        |e| stream_err(e).is_none() && e.to_string().contains("resolver gave dictionary"),
        || {
            let d4 = d4.clone();
            ReaderBuilder::new().dict_resolver(move |_| Ok(Some(d4.clone())))
        },
    );
    // dicts go before the resolver.
    let mut got = Vec::new();
    ReaderBuilder::new()
        .dicts([dicts[3].clone()])
        .dict_resolver(|_| Err(io::Error::other("resolver called")))
        .build(&s[..])
        .unwrap()
        .read_to_end(&mut got)
        .unwrap();
    assert!(got == want, "dicts before the resolver");

    // A reader reset to another file decodes it as a new one: its stream that names the
    // dictionary that the file before embeds needs the application's.
    let (s1, _) = stream(6, Some(&dicts[2]), false);
    let (s2, _) = stream(7, Some(&dicts[2]), true);
    let mut r = reader(&s1, &[]);
    r.read_to_end(&mut Vec::new()).unwrap();
    r.reset(&s2);
    let e = r.read_to_end(&mut Vec::new()).unwrap_err();
    assert!(is_missing(&e, dicts[2].id()), "after reset: {e}");
}

/// A resolver or a chunk callback that fails with `Interrupted` stops the reader: as the error
/// the reader keeps, `Interrupted` would make `read_to_end`, which retries it, loop forever.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn interrupted_stops() {
    fn interrupted<T>() -> io::Result<T> {
        Err(io::ErrorKind::Interrupted.into())
    }
    fn stops(s: Vec<u8>, builder: fn() -> ReaderBuilder, what: &str) {
        let e = builder()
            .build(&s[..])
            .unwrap()
            .decode_concurrent(io::sink(), 2);
        assert!(
            e.unwrap_err().kind() != io::ErrorKind::Interrupted,
            "{what}"
        );
        let mut r = builder().build(&s[..]).unwrap();
        for _ in 0..2 {
            let e = r.read(&mut [0; 1]).unwrap_err();
            assert!(e.kind() != io::ErrorKind::Interrupted, "{what}: {e}");
        }
    }
    let d = Dict::from_content(&records(1, 4 << 10), None).unwrap();
    let data = records(2, 20 << 10);
    let mut c = Cfg::new(&d, 8 << 10);
    c.by_id = true;
    stops(
        c.write(&data),
        || ReaderBuilder::new().dict_resolver(|_| interrupted()),
        "resolver",
    );
    let mut w = WriterBuilder::new().build(Vec::new()).unwrap();
    w.add_user_chunk(0x80, b"meta").unwrap();
    w.write_all(&data).unwrap();
    stops(
        w.finish().unwrap(),
        || ReaderBuilder::new().user_chunk_callback(0x80, |_, _| interrupted()),
        "callback",
    );
}

/// `SPEC_DICT.md` 3.2: a stream decodes the same whatever streams come before it. File A embeds
/// Z. File B has streams that embed D0-D2, name Z by ID, embed D3, and name D0 by ID. A+B decodes
/// as A, then B; without Z or D0, A+B stops where B alone does, after the output of A, though A
/// embeds Z and B embeds D0 (Go `TestReaderIndependentStreams`).
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn dict_independent_streams() {
    let ds: Vec<Dict> = (0..5)
        .map(|i| Dict::from_content(&records(40 + i, 4 << 10), None).unwrap())
        .collect();
    let (z, d0) = (&ds[4], &ds[0]);
    let file = |seed: u64, dicts: &[&Dict], by_id: &[usize]| {
        let (mut b, mut want) = (Vec::new(), Vec::new());
        for (i, d) in dicts.iter().enumerate() {
            let data = records(seed + i as u64, 20 << 10);
            let mut c = Cfg::new(d, 8 << 10);
            (c.by_id, c.method, c.conc) = (by_id.contains(&i), i % 3, i % 2 * 3);
            b.extend(c.write(&data));
            want.extend(data);
        }
        (b, want)
    };
    let (a, a_want) = file(60, &[z], &[]);
    let (b, b_want) = file(70, &[&ds[0], &ds[1], &ds[2], z, &ds[3], d0], &[3, 5]);
    let ab = [&a[..], &b].concat();
    let ab_want = [&a_want[..], &b_want].concat();
    check_read("B", &b, &b_want, &[z.clone(), d0.clone()]);
    check_read("A+B", &ab, &ab_want, &[z.clone(), d0.clone()]);
    for missing in [z, d0] {
        let app: Vec<Dict> = [z, d0]
            .into_iter()
            .filter(|d| d.id() != missing.id())
            .cloned()
            .collect();
        check_err(
            "A+B",
            &ab,
            |e| is_missing(e, missing.id()),
            || ReaderBuilder::new().dicts(app.clone()),
        );
        let (mut got_b, mut got_ab) = (Vec::new(), Vec::new());
        let eb = reader(&b, &app).read_to_end(&mut got_b).unwrap_err();
        let eab = reader(&ab, &app).read_to_end(&mut got_ab).unwrap_err();
        assert!(is_missing(&eb, missing.id()) && is_missing(&eab, missing.id()));
        assert!(!got_b.is_empty() && got_ab == [&a_want[..], &got_b].concat());
    }
}

/// Streams with a dictionary at every level, embedded and named by ID, written every way and read
/// every way, with content-only dictionaries and Go's built ones, and blocks from 4 KiB with a
/// small content (Go `TestWriterDict`).
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn dict_round_trips() {
    let fx = Fixtures::load();
    let content = records(1, 128 << 10);
    // Random data gives stored blocks.
    let mut data = records(2, 700 << 10);
    data[10 << 10..90 << 10].copy_from_slice(&random(3, 80 << 10));
    let cases = [
        (
            "empty",
            Dict::from_content(&[], None).unwrap(),
            4 << 10,
            60 << 10,
        ),
        (
            "1k",
            Dict::from_content(&content[..1000], Some(500)).unwrap(),
            4 << 10,
            60 << 10,
        ),
        (
            "128k",
            Dict::from_content(&content, None).unwrap(),
            192 << 10,
            700 << 10,
        ),
        ("L2", fx.dict("L2"), 64 << 10, 400 << 10),
        ("S5", fx.dict("S5"), 64 << 10, 400 << 10),
        ("comment", fx.dict("comment"), 32 << 10, 200 << 10),
    ];
    for (ci, (name, d, block_size, n)) in cases.iter().enumerate() {
        let data = &data[..*n];
        for (li, &level) in LEVELS.iter().enumerate() {
            let k = ci + li;
            for by_id in [false, true] {
                let c = Cfg {
                    level,
                    block_size: *block_size,
                    dict: Some(d.clone()),
                    by_id,
                    conc: [0, 1, 4][k % 3],
                    method: k / 3 % 3,
                };
                let tag = format!(
                    "{name}, {level:?}, block size {block_size}, by ID {by_id}, concurrency {}, method {}",
                    c.conc, c.method
                );
                let s = c.write(data);
                let simd = level.is_some_and(Level::is_simd);
                let hdr = make_dict_stream_header(*block_size, simd);
                let typ = if by_id {
                    CHUNK_TYPE_DICT_ID
                } else {
                    CHUNK_TYPE_DICT
                };
                assert!(
                    s.starts_with(&hdr) && s[hdr.len()] == typ,
                    "{tag}: {:x?}",
                    &s[..12]
                );
                // Blocks hold the block size less the content.
                let sizes: Vec<usize> = chunks(&s)
                    .into_iter()
                    .filter(|&(t, _)| t <= CHUNK_TYPE_MINLZ_SIMD)
                    .map(|(_, n)| n)
                    .collect();
                let room = block_size - d.content_size();
                assert!(sizes.iter().all(|&n| n <= room), "{tag}: {sizes:?}");
                if c.method != 2 || c.conc > 0 {
                    assert_eq!(sizes[0], room.min(data.len()), "{tag}");
                }
                if by_id {
                    check_read(&tag, &s, data, std::slice::from_ref(d));
                    check_err(&tag, &s, |e| is_missing(e, d.id()), ReaderBuilder::new);
                } else {
                    check_read(&tag, &s, data, &[]);
                }
            }
        }
    }
}

/// The writers encode the blocks of a stream with a phrase book as `Dict::encode` does, of type 5
/// with entries and of type 0 without content and entries, at the classic levels, which take
/// entries but for SuperFast, and of type 4 with entries at the SIMD levels.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn dict_phrase_blocks() {
    let fx = Fixtures::load();
    // The records of the dictionaries of the fixtures.
    let data = &fx.files["inputs/stream"];
    let mut types = [0; 6];
    for (name, d) in [("L2", fx.dict("L2")), ("phrases", fx.dict("phrases"))] {
        for level in LEVELS[1..].iter().flatten() {
            for conc in [0, 3] {
                let c = Cfg {
                    level: Some(*level),
                    conc,
                    ..Cfg::new(&d, 64 << 10)
                };
                let tag = format!("{name}, {level:?}, concurrency {conc}");
                let s = c.write(data);
                check_read(&tag, &s, data, &[]);
                let (mut b, mut pos) = (&s[..], 0);
                while b.len() >= CHUNK_HEADER_SIZE {
                    let n = read_chunk_len(&b[1..]);
                    let chunk = &b[CHUNK_HEADER_SIZE..CHUNK_HEADER_SIZE + n];
                    let size = match b[0] {
                        CHUNK_TYPE_UNCOMPRESSED_DATA => n - CHECKSUM_SIZE,
                        t @ (CHUNK_TYPE_MINLZ_COMPRESSED_DATA | CHUNK_TYPE_MINLZ_SIMD) => {
                            let check = if t == CHUNK_TYPE_MINLZ_SIMD {
                                SIMD_HASH_SIZE
                            } else {
                                CHECKSUM_SIZE
                            };
                            let body = &chunk[check..];
                            let mut want = Vec::new();
                            let src = &data[pos..];
                            let size = get_uvarint(body).unwrap().0 as usize & ((1 << 24) - 1);
                            d.encode(&mut want, &src[..size], *level, None).unwrap();
                            assert!(want[1..] == *body, "{tag}: the block at {pos} differs");
                            types[block_type(&want) as usize] += 1;
                            size
                        }
                        _ => 0,
                    };
                    pos += size;
                    b = &b[CHUNK_HEADER_SIZE + n..];
                }
                assert_eq!(pos, data.len(), "{tag}");
            }
        }
    }
    assert!(
        types[0] > 0 && types[3] > 0 && types[4] > 0 && types[5] > 0,
        "blocks by type: {types:?}"
    );
}

/// The largest blocks: 8 MiB less a content of 128 KiB.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn dict_8m_blocks() {
    let d = Dict::from_content(&records(1, 128 << 10), None).unwrap();
    let data = records(2, (8 << 20) + (300 << 10));
    for (conc, level) in [(0, Level::Fastest), (2, Level::FastestSimd)] {
        let mut c = Cfg::new(&d, 8 << 20);
        (c.conc, c.level) = (conc, Some(level));
        let s = c.write(&data);
        let sizes: Vec<usize> = chunks(&s)
            .into_iter()
            .filter(|&(t, _)| t <= CHUNK_TYPE_MINLZ_SIMD)
            .map(|(_, n)| n)
            .collect();
        assert_eq!(sizes, [(8 << 20) - (128 << 10), (300 << 10) + (128 << 10)]);
        check_read(&format!("8M {level:?}"), &s, &data, &[]);
    }
}

/// Concatenated streams with and without dictionaries, by every writer.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn dict_concat() {
    let a = Dict::from_content(&records(5, 8 << 10), Some(10)).unwrap();
    let b = Dict::from_content(&records(6, 2 << 10), None).unwrap();
    let (mut s, mut want) = (Vec::new(), Vec::new());
    for (i, d) in [Some(&a), None, Some(&b), Some(&a), None, Some(&b)]
        .into_iter()
        .enumerate()
    {
        let data = records(20 + i as u64, 30 << 10);
        let mut c = Cfg::new(&a, 16 << 10);
        (c.dict, c.by_id, c.conc) = (d.cloned(), i >= 3, i % 2 * 2);
        s.extend(c.write(&data));
        // An empty stream between them.
        s.extend(c.write(&[]));
        want.extend(data);
    }
    check_read("concat", &s, &want, &[a.clone(), b.clone()]);
    check_err("concat", &s, |e| is_missing(e, a.id()), ReaderBuilder::new);
}

/// The options that take dictionaries, the chunks that start a stream, empty streams, user chunks
/// and padding (Go `TestWriterDictOptions`).
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn dict_writer_options() {
    let d = Dict::from_content(&records(1, 8 << 10), None).unwrap();
    // The block size must be larger than the content.
    for bs in [4 << 10, 8 << 10] {
        let e = WriterBuilder::new()
            .block_size(bs)
            .dict(d.clone())
            .build(Vec::new());
        assert_eq!(e.err().unwrap().kind(), io::ErrorKind::InvalidInput);
        let e = MtWriterBuilder::new()
            .block_size(bs)
            .dict_by_id(d.clone())
            .build(Vec::new());
        assert_eq!(e.err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    let data = records(2, 100 << 10);
    for conc in [0, 4] {
        for by_id in [false, true] {
            // A user chunk that starts the stream follows the dictionary chunk.
            let s = if conc == 0 {
                let b = WriterBuilder::new().block_size(32 << 10);
                let b = if by_id {
                    b.dict_by_id(d.clone())
                } else {
                    b.dict(d.clone())
                };
                let mut w = b.padding(1000).build(Vec::new()).unwrap();
                w.add_user_chunk(0x80, b"user").unwrap();
                w.write_all(&data).unwrap();
                w.finish().unwrap()
            } else {
                let b = MtWriterBuilder::new()
                    .block_size(32 << 10)
                    .concurrency(conc);
                let b = if by_id {
                    b.dict_by_id(d.clone())
                } else {
                    b.dict(d.clone())
                };
                let mut w = b.padding(1000).build(Vec::new()).unwrap();
                w.add_user_chunk(0x80, b"user").unwrap();
                w.write_all(&data).unwrap();
                w.finish().unwrap()
            };
            let types: Vec<u8> = chunks(&s).iter().map(|c| c.0).collect();
            let dict_type = if by_id {
                CHUNK_TYPE_DICT_ID
            } else {
                CHUNK_TYPE_DICT
            };
            assert_eq!(
                types[..4],
                [
                    CHUNK_TYPE_STREAM_IDENTIFIER,
                    dict_type,
                    0x80,
                    CHUNK_TYPE_MINLZ_COMPRESSED_DATA
                ]
            );
            assert_eq!(
                types[types.len() - 2..],
                [CHUNK_TYPE_EOF, CHUNK_TYPE_PADDING]
            );
            assert_eq!(
                s.len() % 1000,
                0,
                "concurrency {conc}: padded to {}",
                s.len()
            );
            check_read("user chunk", &s, &data, std::slice::from_ref(&d));
        }
    }
    // An empty stream doesn't start, however it is written.
    for conc in [0, 4] {
        for method in 0..3 {
            let mut c = Cfg::new(&d, 32 << 10);
            (c.conc, c.method, c.by_id) = (conc, method, true);
            assert_eq!(c.write(&[]), eof(0), "concurrency {conc}, method {method}");
        }
    }
}

/// Streams embed dictionaries without their comments; readers take embedded dictionaries with a
/// comment too, with the same ID (`SPEC_DICT.md` 1.1, Go `TestWriterDictComment`).
#[test]
#[cfg_attr(miri, ignore = "reads the fixture zip")]
fn dict_comment() {
    let d = Fixtures::load().dict("comment");
    let bare = d.with_comment("").unwrap();
    assert!(!d.comment().is_empty() && bare.as_bytes().len() < d.as_bytes().len());
    let data = records(2, 300 << 10);
    let s = Cfg::new(&d, 32 << 10).write(&data);
    let at = CHUNK_HEADER_SIZE + s[1] as usize;
    let n = bare.as_bytes().len();
    assert!(
        s[at..at + CHUNK_HEADER_SIZE + n] == dict_chunk(&bare),
        "embeds the comment"
    );
    check_read("embedded", &s, &data, &[]);
    let mut c = Cfg::new(&d, 32 << 10);
    c.by_id = true;
    let by_id = c.write(&data);
    check_read(
        "by ID, with the comment",
        &by_id,
        &data,
        std::slice::from_ref(&d),
    );
    check_read("by ID, without", &by_id, &data, std::slice::from_ref(&bare));
    // A stream that embeds the dictionary with its comment.
    let commented = [&s[..at], &dict_chunk(&d), &s[at + CHUNK_HEADER_SIZE + n..]].concat();
    check_read("commented", &commented, &data, &[]);
    // Such a chunk is the dictionary the reader has, not parsed again, so decode buffers that hold
    // its content keep it.
    let mut r = reader(&[], &[]);
    let first = r.dict_of(d.as_bytes()).unwrap();
    assert!(
        r.dict_of(d.as_bytes()).unwrap().is(&first.tag()),
        "parsed again"
    );
    let mut r = reader(&[], std::slice::from_ref(&d));
    assert!(
        r.dict_of(d.as_bytes()).unwrap().is(&d.tag()),
        "not the application's"
    );
}

/// Indexes of streams with a dictionary list the stream, in chunk 0x41, and count the padding in
/// the compressed size (`SPEC_DICT.md` 3.4, `SPEC.md` 4.12.1).
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn dict_index() {
    let d = Dict::from_content(&records(1, 8 << 10), None).unwrap();
    let data = records(2, 600 << 10);
    for (conc, by_id, pad) in [
        (0, false, 0),
        (0, true, 4096),
        (3, false, 4096),
        (3, true, 0),
    ] {
        let tag = format!("concurrency {conc}, by ID {by_id}, padding {pad}");
        let (s, idx) = if conc == 0 {
            let b = WriterBuilder::new()
                .block_size(64 << 10)
                .padding(pad)
                .append_index();
            let b = if by_id {
                b.dict_by_id(d.clone())
            } else {
                b.dict(d.clone())
            };
            let mut w = b.build(Vec::new()).unwrap();
            w.write_all(&data).unwrap();
            w.close_index().unwrap()
        } else {
            let b = MtWriterBuilder::new()
                .block_size(64 << 10)
                .padding(pad)
                .append_index();
            let b = b.concurrency(conc);
            let b = if by_id {
                b.dict_by_id(d.clone())
            } else {
                b.dict(d.clone())
            };
            let mut w = b.build(Vec::new()).unwrap();
            w.write_all(&data).unwrap();
            w.close_index().unwrap()
        };
        assert_eq!(idx[0], CHUNK_TYPE_INDEX_DICT, "{tag}");
        assert!(s.ends_with(&idx), "{tag}: the stream ends with its index");
        if pad > 1 {
            assert_eq!(s.len() % pad as usize, 0, "{tag}");
        }
        let mut ix = Index::default();
        ix.load(&idx).unwrap();
        assert_eq!(ix.total_uncompressed(), Some(data.len() as u64), "{tag}");
        assert_eq!(
            ix.total_compressed(),
            Some((s.len() - idx.len()) as u64),
            "{tag}"
        );
        let st = ix.streams();
        assert_eq!(st.len(), 1, "{tag}");
        assert_eq!(
            (st[0].offset(), st[0].dict_id()),
            (0, Some(d.id())),
            "{tag}"
        );
        let size = (!by_id).then(|| CHUNK_HEADER_SIZE + d.as_bytes().len());
        assert_eq!(st[0].dict_chunk_size(), size, "{tag}");
        assert_eq!(
            st[0].identifier(),
            &make_dict_stream_header(64 << 10, false)[9..],
            "{tag}"
        );
        // Every entry is in the stream, after its dictionary chunk.
        let start = (11
            + if by_id {
                12
            } else {
                CHUNK_HEADER_SIZE + d.as_bytes().len()
            }) as u64;
        assert!(ix.offsets().iter().all(|o| o.compressed >= start), "{tag}");
        check_read(&tag, &s, &data, std::slice::from_ref(&d));
    }
}

/// Streams after one another that embed the same dictionary share the reader's copy, so its
/// decode buffer keeps the content (Go `TestReaderDictReuse`); `max_dict_size` must be positive.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn dict_reuse() {
    let d = Dict::from_content(&records(1, 4 << 10), None).unwrap();
    let data = records(2, 40 << 10);
    let one = Cfg::new(&d, 16 << 10).write(&data);
    let two = [&one[..], &one].concat();
    let mut r = reader(&two, &[]);
    let mut first = vec![0; data.len()];
    r.read_exact(&mut first).unwrap();
    let tag = r.dict.as_ref().unwrap().tag();
    let mut rest = Vec::new();
    r.read_to_end(&mut rest).unwrap();
    assert!(first == data && rest == data);
    assert!(
        r.dict.as_ref().unwrap().is(&tag),
        "another copy of the dictionary"
    );
    let e = ReaderBuilder::new().max_dict_size(0).build(&two[..]);
    assert_eq!(e.err().unwrap().kind(), io::ErrorKind::InvalidInput);
}

/// Writes the seeds of the fuzz target `dict_stream` (`fuzz/RUNBOOK.md` §1): the fixture streams,
/// and streams written as Go's `FuzzDictStreamRef` writes its seeds, with the edits it adds, and
/// round trips with each fixture dictionary. The application dictionaries of the target are
/// `L6` and `c4k`, bits 0 and 1 of the flags.
#[test]
#[ignore = "writes fuzz/corpus, see fuzz/RUNBOOK.md §1"]
fn write_fuzz_seeds() {
    let fx = Fixtures::load();
    let (app0, app1, other) = (fx.dict("L6"), fx.dict("c4k"), fx.dict("sawyer"));
    let seed = |flags: u8, edits: &[u8], s: &[u8]| {
        [&[flags, (edits.len() / 2) as u8][..], edits, s].concat()
    };
    let mut seeds = Vec::new();
    for (name, b) in &fx.files {
        if name.starts_with("streams/") {
            seeds.push(seed(3, &[], b));
            seeds.push(seed(0, &[], b));
        }
    }
    let mut all = Vec::new();
    let opts: [(Option<&Dict>, bool, Option<Level>, bool); 6] = [
        (Some(&app0), false, Some(Level::Balanced), false),
        (Some(&app0), true, Some(Level::BalancedSimd), false),
        (Some(&app1), true, Some(Level::Balanced), true),
        (Some(&app1), false, Some(Level::FastestSimd), true),
        (Some(&other), false, Some(Level::Smallest), false),
        (None, false, Some(Level::SuperFastSimd), false),
    ];
    for (i, (d, by_id, level, index)) in opts.into_iter().enumerate() {
        // The random bytes give stored blocks.
        let data = [records(10 + i as u64, 20 << 10), random(i as u64, 9000)].concat();
        let s = if index {
            let b = WriterBuilder::new()
                .block_size(32 << 10)
                .level(level.unwrap());
            let b = match d {
                Some(d) if by_id => b.dict_by_id(d.clone()),
                Some(d) => b.dict(d.clone()),
                None => b,
            };
            let mut w = b.append_index().build(Vec::new()).unwrap();
            w.write_all(&data).unwrap();
            w.finish().unwrap()
        } else {
            let mut c = Cfg::new(&app0, 32 << 10);
            (c.dict, c.by_id, c.level, c.method) = (d.cloned(), by_id, level, i % 3);
            c.write(&data)
        };
        seeds.push(seed(i as u8 & 7, &[], &s));
        all.extend(s);
    }
    // The first stream embeds the dictionary that the second names: without it from the
    // application, that one stops.
    seeds.extend([
        seed(3, &[], &all),
        seed(2 | 4, &[], &all),
        seed(1 | 8, &[], &all),
    ]);
    // A dictionary chunk copied in front of a block, and a block copied to a stream with another
    // dictionary.
    seeds.extend([seed(3 | 4, &[1, 5], &all), seed(3 | 4, &[14, 3], &all)]);
    // The first stream without its EOF chunk: readers stop at the identifier after it.
    let mut n = 0;
    let mut b = &all[..];
    while b[0] != CHUNK_TYPE_EOF {
        b = &b[CHUNK_HEADER_SIZE + read_chunk_len(&b[1..])..];
        n += 1;
    }
    seeds.push(seed(3, &[n, 255], &all));
    // With the index of all, which lists the streams (SPEC_DICT.md 3.4).
    let idx = crate::index::index_stream(&all[..]).unwrap();
    seeds.push(seed(3 | 4, &[], &[&all[..], &idx].concat()));
    // Round trips with every dictionary, at levels and block sizes that vary with it.
    let data = records(7, 6000);
    for i in 0..fx.files.keys().filter(|n| n.starts_with("dicts/")).count() as u8 {
        let flags = 0x10 | (i & 3) << 5;
        seeds.push(
            [
                &[flags, i, i.wrapping_mul(5), i, i.wrapping_mul(3)][..],
                &data,
            ]
            .concat(),
        );
    }
    crate::fuzz_seeds::save("dict_stream", seeds);
}
