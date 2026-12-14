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

//! Go's `FuzzDictStreamRef`, as far as Rust has the pieces: streams with dictionaries, embedded
//! and named by ID, decode alike with `Read`, `decode_concurrent` and `skip`, each with the
//! application dictionaries that the input selects: the same output, also up to an error, an
//! error for the same inputs, and a missing dictionary, with its ID, for the same ones. Rust has
//! no reference stream decoder, so the decoders are checked against each other, and streams that
//! decode are also read from the entries of their index (`build_at`, `ReadSeeker`), which must
//! give the same output. A second mode writes the input with a dictionary that it selects, with
//! both writers, at any level and block size, and reads it back every way.
//!
//! The input is a flags byte, then:
//! - bit 4 clear (decode): the number of edits, two bytes per edit, and the stream. The bits
//!   0-1 select the application dictionaries `APP`. With bit 2 the IDs of embedded dictionaries
//!   are set to their hash and checksums are ignored, so mutations get past them. With bit 3
//!   `Read` reads in pieces of 1000 bytes, which decode in the reader's buffer after the content.
//!   An edit copies chunk `e[0]` in front of chunk `e[1]`, or removes it if `e[1]` is 255, which
//!   mutations of bytes hardly do (Go `testEditChunks`).
//! - bit 4 set (round trip): a dictionary of the fixtures, a level, a block size and a writer
//!   byte, then the data. Bit 5 names the dictionary by ID, bit 6 appends the index.
//!
//! Seeds: the fixture streams of `tests/fixtures/dict.zip` and streams written as Go's fuzzer
//! writes its seeds, see `RUNBOOK.md` §1.
//!
//! Run with `cargo +nightly fuzz run dict_stream -- -max_total_time=60`.

#![no_main]

mod common;
#[allow(dead_code)]
#[path = "../../src/unzip.rs"]
mod unzip;

use std::io::{self, Cursor, Read, Write};
use std::sync::{Arc, OnceLock};

use libfuzzer_sys::fuzz_target;
use minlz::index::{Index, index_stream};
use minlz::stream::{Error, MtWriterBuilder, ReadSeeker, ReaderBuilder, WriterBuilder};
use minlz::{Dict, Level};

/// The application dictionaries, which streams name by ID; streams only embed others. The fixture
/// streams name these.
const APP: [&str; 2] = ["L6", "c4k"];
/// Inputs whose blocks would decode to more cost memory and time only.
const MAX_OUT: usize = 16 << 20;
/// Embedded dictionaries a stream may parse: a few bytes can hold a phrase book that decodes to
/// 4 MiB.
const MAX_PARSES: usize = 16;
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

/// The dictionaries of the fixtures, by name, in the order of the zip.
fn fixed() -> &'static [(String, Dict)] {
    static F: OnceLock<Vec<(String, Dict)>> = OnceLock::new();
    F.get_or_init(|| {
        unzip::unzip(include_bytes!("../../tests/fixtures/dict.zip"))
            .into_iter()
            .filter_map(|(n, b)| {
                let name = n.strip_prefix("dicts/")?.strip_suffix(".mzd")?.to_string();
                Some((name, Dict::parse(&b).expect(&n)))
            })
            .collect()
    })
}

fn app(have: u8) -> Vec<Dict> {
    APP.iter()
        .enumerate()
        .filter(|&(j, _)| have >> j & 1 != 0)
        .map(|(_, &n)| fixed().iter().find(|(f, _)| f == n).unwrap().1.clone())
        .collect()
}

/// The chunks of `b`; a cut chunk at the end is whole.
fn chunks(mut b: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    while b.len() >= 4 {
        let n = (4 + (b[1] as usize | (b[2] as usize) << 8 | (b[3] as usize) << 16)).min(b.len());
        out.push(&b[..n]);
        b = &b[n..];
    }
    if !b.is_empty() {
        out.push(b);
    }
    out
}

/// The stream `b` with its chunks edited by the pairs of `edits` (Go `testEditChunks`).
fn edit(b: &[u8], edits: &[u8]) -> Vec<u8> {
    let mut cs = chunks(b);
    let (mut copied, mut moved) = (0, 0);
    for e in edits.as_chunks::<2>().0 {
        if cs.is_empty() || moved > 1 << 24 {
            break;
        }
        moved += cs.len();
        let i = e[0] as usize % cs.len();
        if e[1] == 255 {
            cs.remove(i);
        } else if copied <= 1 << 20 {
            copied += cs[i].len();
            if copied <= 1 << 20 {
                let c = cs[i];
                cs.insert(e[1] as usize % (cs.len() + 1), c);
            }
        }
    }
    cs.concat()
}

/// Prepares the stream `b` as Go's `testRefPrep` does where Rust has no reference: with `fix`,
/// the IDs of embedded dictionaries become their hash. Returns `None` if its blocks decode to more
/// than [`MAX_OUT`], or with `fix` it has more than [`MAX_PARSES`] dictionary chunks.
fn prep(b: Vec<u8>, fix: bool) -> Option<Vec<u8>> {
    let (mut out, mut size, mut parses) = (Vec::with_capacity(b.len()), 0usize, 0);
    for c in chunks(&b) {
        let data = c.get(4..).unwrap_or(&[]);
        let declared = |sum: usize| {
            data.get(sum..)
                .and_then(common::uvarint)
                .map_or(0, |(v, _)| (v & 0xff_ffff) as usize)
        };
        match c[0] {
            0x01 => size += data.len().saturating_sub(4),
            0x02 | 0x03 => size += declared(4),
            0x10 => size += declared(8),
            0x21 if fix && data.len() >= 8 => {
                parses += 1;
                if parses > MAX_PARSES {
                    return None;
                }
                out.extend_from_slice(&c[..4]);
                out.extend_from_slice(&common::fix_id(data));
                continue;
            }
            _ => {}
        }
        if size > MAX_OUT {
            return None;
        }
        out.extend_from_slice(c);
    }
    Some(out)
}

fn missing(e: &io::Error) -> Option<u64> {
    match e.get_ref().and_then(|i| i.downcast_ref::<Error>()) {
        Some(&Error::DictMissing(id)) => Some(id),
        _ => None,
    }
}

/// Reads `r` to its end, in pieces of `piece` bytes.
fn read_all(r: &mut impl Read, piece: usize) -> (Vec<u8>, io::Result<()>) {
    let (mut out, mut p) = (Vec::new(), vec![0; piece]);
    loop {
        match r.read(&mut p) {
            Ok(0) => return (out, Ok(())),
            Ok(n) => out.extend_from_slice(&p[..n]),
            Err(e) => return (out, Err(e)),
        }
    }
}

/// Checks that `stream` decodes alike every way with the dictionaries `dicts`, and returns its
/// output if it decodes.
fn decode(stream: &[u8], dicts: &[Dict], ignore_crc: bool, piece: usize) -> Option<Vec<u8>> {
    let builder = || {
        let b = ReaderBuilder::new().dicts(dicts.iter().cloned());
        if ignore_crc { b.ignore_crc() } else { b }
    };
    let (want, res) = read_all(&mut builder().build(stream).unwrap(), piece);
    let mut conc = Vec::new();
    let cres = builder()
        .build(stream)
        .unwrap()
        .decode_concurrent(&mut conc, 2)
        .map(drop);
    match (&res, &cres) {
        (Ok(()), Ok(())) => {}
        (Err(e), Err(ce)) => assert_eq!(
            missing(e),
            missing(ce),
            "Read: {e}, decode_concurrent: {ce}"
        ),
        _ => panic!("Read: {res:?}, decode_concurrent: {cres:?}"),
    }
    assert!(
        conc == want,
        "decode_concurrent: {} bytes, Read {}",
        conc.len(),
        want.len()
    );
    res.ok()?;

    // Skip doesn't decode the blocks it skips, so only valid streams must skip as they read.
    // Sometimes past the end.
    let skip = stream.len() % (want.len() + 2);
    let mut r = builder().build(stream).unwrap();
    let res = r.skip(skip as u64);
    if skip > want.len() {
        assert!(res.is_err(), "skip({skip}) past the end of {}", want.len());
        return Some(want);
    }
    res.unwrap_or_else(|e| panic!("skip({skip}): {e}"));
    let (tail, res) = read_all(&mut r, 1 << 16);
    res.unwrap_or_else(|e| panic!("read after skip({skip}): {e}"));
    assert!(tail == want[skip..], "skip({skip})");
    Some(want)
}

/// Checks that readers that start at the entries of the index of `stream`, which decodes to
/// `want`, read on as the whole decode does.
fn starts(stream: &[u8], want: &[u8], dicts: &[Dict], ignore_crc: bool) {
    let Ok(idx) = index_stream(stream) else {
        return;
    };
    let mut ix = Index::default();
    ix.load(&idx).expect("index_stream's index loads");
    let ix = Arc::new(ix);
    let offs: Vec<u64> = ix
        .offsets()
        .iter()
        .flat_map(|e| [e.uncompressed, e.uncompressed + 7])
        .chain([want.len() as u64 / 2])
        .filter(|&o| o < want.len() as u64)
        .take(8)
        .collect();
    let builder = || {
        let b = ReaderBuilder::new().dicts(dicts.iter().cloned());
        if ignore_crc { b.ignore_crc() } else { b }
    };
    for &off in &offs {
        let mut r = builder()
            .build_at(Cursor::new(stream), ix.clone(), off)
            .unwrap_or_else(|e| panic!("build_at({off}): {e}"));
        let (got, res) = read_all(&mut r, 1 << 16);
        res.unwrap_or_else(|e| panic!("read from {off}: {e}"));
        assert!(got == want[off as usize..], "read from {off}");
    }
    let mut rs =
        ReadSeeker::with_index(builder().build(Cursor::new(stream)).unwrap(), &idx).unwrap();
    for &off in offs.iter().rev() {
        let mut got = vec![0; 100.min(want.len() - off as usize)];
        rs.read_exact_at(&mut got, off)
            .unwrap_or_else(|e| panic!("read_at({off}): {e}"));
        assert!(got == want[off as usize..][..got.len()], "read_at({off})");
    }
}

/// Writes `data` with a dictionary, level, block size and writer that `sel` selects, and reads it
/// back every way.
fn round_trip(flags: u8, sel: &[u8; 4], data: &[u8]) {
    let f = fixed();
    let d = &f[sel[0] as usize % f.len()].1;
    let level = LEVELS[sel[1] as usize % LEVELS.len()];
    let bs = (d.content_size() + (4 << 10 << (sel[2] % 8))).min(8 << 20);
    let (conc, method) = (sel[3] as usize % 4, sel[3] as usize / 4 % 3);
    let (by_id, index) = (flags & 0x20 != 0, flags & 0x40 != 0);
    let stream = if conc == 0 {
        let b = WriterBuilder::new().block_size(bs);
        let b = match level {
            Some(l) => b.level(l),
            None => b.uncompressed(),
        };
        let b = if by_id {
            b.dict_id(d.clone())
        } else {
            b.dict(d.clone())
        };
        let b = if index { b.append_index() } else { b };
        let b = if method == 2 { b.flush_on_write() } else { b };
        let mut w = b.build(Vec::new()).unwrap();
        match method {
            0 => data.chunks(1001).for_each(|c| w.write_all(c).unwrap()),
            _ => w.write_all(data).unwrap(),
        }
        w.finish().unwrap()
    } else {
        let b = MtWriterBuilder::new().block_size(bs).concurrency(conc);
        let b = match level {
            Some(l) => b.level(l),
            None => b.uncompressed(),
        };
        let b = if by_id {
            b.dict_id(d.clone())
        } else {
            b.dict(d.clone())
        };
        let b = if index { b.append_index() } else { b };
        let mut w = b.build(Vec::new()).unwrap();
        match method {
            0 => data.chunks(1001).for_each(|c| w.write_all(c).unwrap()),
            1 => w.write_all(data).unwrap(),
            _ => w.encode_buffer(data).unwrap(),
        }
        w.finish().unwrap()
    };
    let dicts = if by_id { vec![d.clone()] } else { vec![] };
    let got = decode(&stream, &dicts, false, 1000).expect("the stream decodes");
    assert!(got == data, "round trip");
    starts(&stream, data, &dicts, false);
}

fuzz_target!(|data: &[u8]| {
    let Some((&flags, rest)) = data.split_first() else {
        return;
    };
    if flags & 0x10 != 0 {
        if let Some((sel, data)) = rest.split_first_chunk::<4>() {
            round_trip(flags, sel, data);
        }
        return;
    }
    let Some((&n, rest)) = rest.split_first() else {
        return;
    };
    let (edits, stream) = rest.split_at((2 * n as usize).min(rest.len()));
    let fix = flags & 4 != 0;
    let Some(stream) = prep(edit(stream, edits), fix) else {
        return;
    };
    let dicts = app(flags & 3);
    let piece = if flags & 8 != 0 { 1000 } else { 32 << 10 };
    if let Some(want) = decode(&stream, &dicts, fix, piece) {
        starts(&stream, &want, &dicts, fix);
    }
});
