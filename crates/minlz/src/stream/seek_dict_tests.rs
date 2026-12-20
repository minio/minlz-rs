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

//! Seeks and starts at index entries in streams with dictionaries (`SPEC_DICT.md` 3.4, A.3), and
//! streams without their EOF chunk (`SPEC.md` 4.6), ported from Go's `seek_simd_test.go` and
//! `reader_test.go`.

use std::io::{self, BufRead, Cursor, Read, Seek, SeekFrom};
use std::sync::Arc;

use super::dict_tests::{
    Cfg, Fixtures, block_chunk, check_err, chunk, dict_chunk, eof, id_chunk, is_corrupt,
    is_missing, reader, records, remote_ref, stream_err,
};
use super::format::{
    CHUNK_HEADER_SIZE, CHUNK_TYPE_DICT, CHUNK_TYPE_EOF, CHUNK_TYPE_PADDING,
    CHUNK_TYPE_REMOTE_BLOCK_REF, MAGIC_BODY, make_dict_stream_header, make_stream_header,
    read_chunk_len,
};
use super::{Error, ReadSeeker, Reader, ReaderBuilder};
use crate::block::Level;
use crate::dict::Dict;
use crate::index::{CHUNK_TYPE_INDEX_DICT, Index, StreamInfo, index_stream};

/// A stream of a test file: its dictionary, by ID or embedded, its level and input size.
struct Part {
    dict: Option<Dict>,
    by_id: bool,
    level: Level,
    size: usize,
}

fn part(dict: Option<&Dict>, by_id: bool, level: Level) -> Part {
    Part {
        dict: dict.cloned(),
        by_id,
        level,
        size: 200 << 10,
    }
}

/// The streams of `parts`, their output, and the uncompressed and compressed offsets where each
/// starts (Go's `build` in `TestReadSeekerDict`).
fn build(parts: &[Part]) -> (Vec<u8>, Vec<u8>, Vec<u64>, Vec<u64>) {
    let (mut stream, mut want, mut starts, mut cstarts) = (vec![], vec![], vec![], vec![]);
    for (i, p) in parts.iter().enumerate() {
        let data = records(20 + i as u64, p.size);
        let c = Cfg {
            level: Some(p.level),
            block_size: 32 << 10,
            dict: p.dict.clone(),
            by_id: p.by_id,
            conc: 2 * (i % 2),
            method: i % 3,
        };
        starts.push(want.len() as u64);
        cstarts.push(stream.len() as u64);
        stream.extend(c.write(&data));
        want.extend(data);
    }
    (stream, want, starts, cstarts)
}

/// The index that `index_stream` makes of `stream`, which must list the streams at
/// `cstarts[k]` for `k` in `listed`, the index loaded, and the offsets of its entries and of 777
/// bytes after them.
fn index(stream: &[u8], cstarts: &[u64], listed: &[usize]) -> (Vec<u8>, Arc<Index>, Vec<u64>) {
    let b = index_stream(stream).unwrap();
    let mut ix = Index::default();
    ix.load(&b).unwrap();
    assert_eq!(b[0], CHUNK_TYPE_INDEX_DICT);
    let at: Vec<u64> = ix.streams().iter().map(StreamInfo::offset).collect();
    let want: Vec<u64> = listed.iter().map(|&k| cstarts[k]).collect();
    assert_eq!(at, want, "listed streams");
    let offs = ix
        .offsets()
        .iter()
        .flat_map(|e| [e.uncompressed, e.uncompressed + 777])
        .collect();
    (b, Arc::new(ix), offs)
}

/// An index with the totals of `ix`, its streams after `f`, and the entries `offs`.
fn rebuild(
    ix: &Index,
    offs: &[(u64, u64)],
    f: impl Fn(&mut Vec<(u64, Vec<u8>, Option<(u64, usize)>)>),
) -> Vec<u8> {
    let mut ss: Vec<_> = ix
        .streams()
        .iter()
        .map(|s| {
            let d = s.dict_id().map(|id| (id, s.dict_chunk_size().unwrap_or(0)));
            (s.offset(), s.identifier().to_vec(), d)
        })
        .collect();
    f(&mut ss);
    let mut out = Index::new();
    for (off, id, d) in ss {
        let mut s = StreamInfo::new(off, &id).unwrap();
        if let Some((id, size)) = d {
            s.set_dict(id, size);
        }
        out.list_stream(s);
    }
    for &(c, u) in offs {
        out.add(c, u).unwrap();
    }
    let mut b = Vec::new();
    out.append_to(&mut b, ix.total_uncompressed(), ix.total_compressed())
        .unwrap();
    b
}

fn entries(ix: &Index) -> Vec<(u64, u64)> {
    ix.offsets()
        .iter()
        .map(|o| (o.compressed, o.uncompressed))
        .collect()
}

/// The output of `file` read to its end from the uncompressed `off` with a reader that starts at
/// an entry of `ix`. If the start leaves no decoded bytes, `append_to` from there must give the
/// same, and fail or succeed alike, with the same missing dictionary if one is (Go
/// `testEntryRead`).
fn entry_read(ix: &Arc<Index>, file: &[u8], off: u64, dicts: &[Dict]) -> io::Result<Vec<u8>> {
    let new_reader = || {
        ReaderBuilder::new().dicts(dicts.iter().cloned()).build_at(
            Cursor::new(file),
            ix.clone(),
            off,
        )
    };
    let mut r = new_reader()?;
    let whole = r.decoded_pos == r.decoded.len();
    let mut got = Vec::new();
    let res = r.read_to_end(&mut got);
    if whole {
        let mut app = Vec::new();
        let ares = new_reader()?.append_to(&mut app, None, 2);
        let missing = |e: &io::Error| match stream_err(e) {
            Some(&Error::DictMissing(id)) => Some(id),
            _ => None,
        };
        assert!(
            ares.is_ok() == res.is_ok()
                && app == got
                && res.as_ref().err().map(missing) == ares.as_ref().err().map(missing),
            "append_to from {off}: {} bytes, {ares:?}; read: {} bytes, {res:?}",
            app.len(),
            got.len()
        );
    }
    match res {
        Ok(_) => Ok(got),
        Err(e) => Err(io::Error::new(e.kind(), PartialRead(got, e))),
    }
}

/// The output before the error of a read.
#[derive(Debug)]
struct PartialRead(Vec<u8>, io::Error);

impl std::fmt::Display for PartialRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} after {} bytes", self.1, self.0.len())
    }
}

impl std::error::Error for PartialRead {}

/// The inner error and the output before it of an error of [`entry_read`].
fn partial(e: &io::Error) -> (&[u8], &io::Error) {
    match e.get_ref().and_then(|i| i.downcast_ref::<PartialRead>()) {
        Some(p) => (&p.0, &p.1),
        None => (&[], e),
    }
}

/// Checks that readers that start at each entry of `index`, a whole index chunk, decode `file`
/// with the application's dictionaries `app` to the end of `want`, its output, unless a stream
/// from the entry's on that the index lists names a dictionary by ID that `app` lacks, where they
/// stop at the start of the first such stream, or output nothing in it, and report it missing.
/// Also checks seeks to `offs` in both directions with `ReadSeeker` and `build_at` (Go
/// `testIndexDecode`, without the reference decoder, which Rust lacks).
fn index_decode(name: &str, file: &[u8], index: &[u8], want: &[u8], offs: &[u64], app: &[Dict]) {
    let mut ix = Index::default();
    ix.load(index).unwrap();
    let ix = Arc::new(ix);
    for (n, e) in ix.offsets().iter().enumerate() {
        let res = entry_read(&ix, file, e.uncompressed, app);
        // The entry is in the last stream listed at or before it.
        let k = ix.stream_at(e.compressed).unwrap_or(0);
        let stop = ix.streams()[k..].iter().find(|s| {
            s.dict_chunk_size().is_none()
                && s.dict_id()
                    .is_some_and(|id| !app.iter().any(|d| d.id() == id))
        });
        let end = match stop {
            None => want.len() as u64,
            Some(s) if s.offset() > e.compressed => {
                // index_stream sums the sizes of the blocks before the stream without decoding
                // them, so without dictionaries.
                let mut before = Index::default();
                before
                    .load(&index_stream(&file[..s.offset() as usize]).unwrap())
                    .unwrap();
                before.total_uncompressed().unwrap()
            }
            Some(_) => e.uncompressed,
        };
        let tag = format!("{name}, entry {n} at {}/{}", e.compressed, e.uncompressed);
        match (stop, res) {
            (None, Ok(got)) => assert!(got == want[e.uncompressed as usize..], "{tag}: output"),
            (None, Err(e)) => panic!("{tag}: {e}"),
            (Some(s), Ok(_)) => panic!("{tag}: no error, want {:?} missing", s.dict_id()),
            (Some(s), Err(err)) => {
                let (got, inner) = partial(&err);
                assert!(is_missing(inner, s.dict_id().unwrap()), "{tag}: {err}");
                assert!(
                    *got == want[e.uncompressed as usize..end as usize],
                    "{tag}: output"
                );
            }
        }
    }
    let mut offs = offs.to_vec();
    for _ in 0..2 {
        let r = ReaderBuilder::new()
            .dicts(app.iter().cloned())
            .build(Cursor::new(file))
            .unwrap();
        let mut rs = ReadSeeker::with_index(r, index).unwrap();
        seek_read(name, &mut rs, want, &offs);
        for &off in offs.iter().filter(|&&o| o < want.len() as u64) {
            let m = 1000.min(want.len() - off as usize);
            let mut r = ReaderBuilder::new()
                .dicts(app.iter().cloned())
                .build_at(Cursor::new(file), ix.clone(), off)
                .unwrap_or_else(|e| panic!("{name}: build_at({off}): {e}"));
            let mut got = vec![0; m];
            r.read_exact(&mut got)
                .unwrap_or_else(|e| panic!("{name}: build_at({off}): {e}"));
            assert!(got == want[off as usize..][..m], "{name}: build_at({off})");
        }
        offs.reverse();
    }
}

/// Checks `read_at` at `offs` of `rs` against `want` (Go `testSeekRead`).
fn seek_read<R: Read + Seek>(name: &str, rs: &mut ReadSeeker<R>, want: &[u8], offs: &[u64]) {
    let mut got = [0; 1000];
    for &off in offs.iter().filter(|&&o| o < want.len() as u64) {
        let m = got.len().min(want.len() - off as usize);
        let n = rs
            .read_at(&mut got[..m], off)
            .unwrap_or_else(|e| panic!("{name}: read_at({off}): {e}"));
        assert!(
            got[..n] == want[off as usize..][..m],
            "{name}: read_at({off})"
        );
    }
}

fn read_seeker<'a>(stream: &'a [u8], index: &[u8], dicts: &[Dict]) -> ReadSeeker<Cursor<&'a [u8]>> {
    let r = ReaderBuilder::new()
        .dicts(dicts.iter().cloned())
        .build(Cursor::new(stream))
        .unwrap();
    ReadSeeker::with_index(r, index).unwrap()
}

/// Counts the bytes read from a source.
struct CountReader<'a> {
    c: Cursor<&'a [u8]>,
    n: u64,
}

impl Read for CountReader<'_> {
    fn read(&mut self, p: &mut [u8]) -> io::Result<usize> {
        let n = self.c.read(p)?;
        self.n += n as u64;
        Ok(n)
    }
}

impl Seek for CountReader<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.c.seek(pos)
    }
}

/// Fails the first seek to the offset `at`, with an error of `kind`.
struct FailSeekBack<'a> {
    c: Cursor<&'a [u8]>,
    at: Option<u64>,
    kind: io::ErrorKind,
}

impl Read for FailSeekBack<'_> {
    fn read(&mut self, p: &mut [u8]) -> io::Result<usize> {
        self.c.read(p)
    }
}

impl Seek for FailSeekBack<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        if let SeekFrom::Start(o) = pos
            && self.at == Some(o)
        {
            self.at = None;
            return Err(io::Error::new(self.kind, "seek failed"));
        }
        self.c.seek(pos)
    }
}

fn new_dict(seed: u64) -> Dict {
    Dict::from_content(&records(seed, 16 << 10), None).unwrap()
}

/// Seeks with `ReadSeeker` and `build_at` into concatenated streams with dictionaries, embedded
/// and named by ID, and without one, through indexes that list the streams (`SPEC_DICT.md` 3.4)
/// (Go `TestReadSeekerDict`, part 1).
#[test]
#[cfg_attr(miri, ignore = "reads the fixture zip")]
fn seek_dict_mixed() {
    let d_a = new_dict(1);
    // A dictionary with a phrase book.
    let d_b = Fixtures::load().dict("L2");
    let (stream, want, starts, cstarts) = build(&[
        part(Some(&d_a), false, Level::Fastest),
        part(None, false, Level::Balanced),
        part(Some(&d_b), true, Level::FastestSimd),
        part(Some(&d_a), true, Level::Smallest),
        part(Some(&d_b), false, Level::BalancedSimd),
    ]);
    let (idx, ix, offs) = index(&stream, &cstarts, &[0, 1, 2, 3, 4]);
    for (k, s) in ix.streams().iter().enumerate() {
        let d = [Some(&d_a), None, Some(&d_b), Some(&d_a), Some(&d_b)][k];
        let size = (k == 0 || k == 4).then(|| CHUNK_HEADER_SIZE + d.unwrap().as_bytes().len());
        assert_eq!(s.dict_id(), d.map(Dict::id), "stream {k}");
        assert_eq!(s.dict_chunk_size(), size, "stream {k}");
        assert_eq!(s.simd(), k == 2 || k == 4, "stream {k}");
    }
    assert!(offs.len() >= 40, "{} entries", ix.offsets().len());
    let app = [d_a.clone(), d_b.clone()];
    index_decode("mixed", &stream, &idx, &want, &offs, &app);

    // After a seek into the stream without a dictionary, reads go on into the streams after it.
    let off = starts[1] + 1000;
    let mut rs = read_seeker(&stream, &idx, &app);
    rs.seek(SeekFrom::Start(off)).unwrap();
    let mut got = Vec::new();
    rs.read_to_end(&mut got).unwrap();
    assert!(got == want[off as usize..], "read on from {off}");
    // A reader that loads another index reads on as before: after a start in stream 0, a 0x40
    // index with entries in stream 1 plays no part in the read into stream 1.
    let in1: Vec<(u64, u64)> = entries(&ix)
        .into_iter()
        .filter(|&(c, _)| c >= cstarts[1] && c < cstarts[2])
        .collect();
    let plain = rebuild(&ix, &in1, |ss| ss.clear());
    let r = ReaderBuilder::new()
        .dicts(app.iter().cloned())
        .build_at(Cursor::new(&stream[..]), ix.clone(), starts[0] + 5000)
        .unwrap();
    let mut other = ReadSeeker::with_index(r, &plain).unwrap();
    let mut got = Vec::new();
    other.read_to_end(&mut got).unwrap();
    assert!(
        got == want[starts[0] as usize + 5000..],
        "read on after another index"
    );

    // A second seek into a stream reads nothing of its start.
    let counted = CountReader {
        c: Cursor::new(&stream),
        n: 0,
    };
    let r = ReaderBuilder::new().build(counted).unwrap();
    let mut rs = ReadSeeker::with_index(r, &idx).unwrap();
    let (e0, e1) = (
        ix.offsets()[1].uncompressed,
        ix.offsets().last().unwrap().uncompressed,
    );
    for (i, (off, min)) in [
        (e0, d_a.as_bytes().len()),
        (e1, d_b.as_bytes().len()),
        (e0, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let n = rs.get_ref().n;
        rs.seek(SeekFrom::Start(off)).unwrap();
        let read = (rs.get_ref().n - n) as usize;
        assert!(
            read >= min && (min > 0 || read == 0),
            "seek {i} read {read} bytes"
        );
    }

    // Tampered indexes: a listed stream whose start differs, or a stream with entries left out, is
    // corrupt to a seek into it. A read from an entry before it reads on as from the start of the
    // file, whatever the index lists.
    let all = entries(&ix);
    let in_k = |k: usize| starts[k] + 50000;
    type Streams = Vec<(u64, Vec<u8>, Option<(u64, usize)>)>;
    let tamper = |name: &str, f: &dyn Fn(&mut Streams), off: u64, read_on: bool| {
        let b = rebuild(&ix, &all, f);
        let mut bad = Index::default();
        bad.load(&b).unwrap_or_else(|e| panic!("{name}: {e}"));
        let res = entry_read(&Arc::new(bad), &stream, off, &app);
        if read_on {
            let got = res.unwrap_or_else(|e| panic!("{name}: read from {off}: {e}"));
            assert!(got == want[off as usize..], "{name}: read from {off}");
            let mut rs = read_seeker(&stream, &b, &app);
            rs.seek(SeekFrom::Start(off))
                .unwrap_or_else(|e| panic!("{name}: seek to {off}: {e}"));
            let mut got = Vec::new();
            rs.read_to_end(&mut got)
                .unwrap_or_else(|e| panic!("{name}: seek to {off} and read on: {e}"));
            assert!(
                got == want[off as usize..],
                "{name}: seek to {off} and read on"
            );
            return;
        }
        let e = res.unwrap_err();
        assert!(is_corrupt(partial(&e).1), "{name}: read from {off}: {e}");
        let e = read_seeker(&stream, &b, &app)
            .read_at(&mut [0; 10], off)
            .unwrap_err();
        assert!(is_corrupt(&e), "{name}: seek to {off}: {e}");
    };
    let flip =
        |id: &mut Option<(u64, usize)>, f: &dyn Fn(&mut (u64, usize))| f(id.as_mut().unwrap());
    tamper(
        "ID",
        &|ss| flip(&mut ss[0].2, &|d| d.0 ^= 1),
        in_k(0),
        false,
    );
    tamper(
        "size",
        &|ss| flip(&mut ss[4].2, &|d| d.1 -= 1),
        in_k(4),
        false,
    );
    // One ID has one size, so the 0x22 chunk is listed as a 0x21 chunk with another ID.
    tamper(
        "0x22 as 0x21",
        &|ss| ss[2].2 = Some((7, 14)),
        in_k(2),
        false,
    );
    tamper("identifier", &|ss| ss[1].1[0] ^= 0x10, in_k(1), false);
    tamper("position", &|ss| ss[4].0 -= 1, in_k(4), false);
    tamper(
        "ID, read on",
        &|ss| flip(&mut ss[4].2, &|d| d.0 ^= 1),
        in_k(3),
        true,
    );
    tamper(
        "size, read on",
        &|ss| flip(&mut ss[4].2, &|d| d.1 -= 1),
        in_k(3),
        true,
    );
    tamper(
        "0x22 as 0x21, read on",
        &|ss| ss[2].2 = Some((7, 14)),
        in_k(1),
        true,
    );
    tamper("stream left out", &|ss| drop(ss.remove(2)), in_k(1), true);
    // A start in a left out stream starts with the stream before, which has no dictionary for its
    // blocks.
    tamper(
        "stream left out, entry in it",
        &|ss| drop(ss.remove(2)),
        in_k(2),
        false,
    );
    tamper(
        "listed identifier of another stream",
        &|ss| (ss[2].1, ss[2].2) = (ss[1].1.clone(), None),
        in_k(1),
        true,
    );
    // A 0x40 index has no streams, so its entries can't start in blocks that use a dictionary.
    tamper("0x40", &|ss| ss.clear(), starts[0] + (40 << 10), false);

    // A listed stream whose identifier or 0x22 chunk in the file is another chunk with the same
    // data, or whose 0x22 chunk has another size.
    let dc = cstarts[2] as usize + CHUNK_HEADER_SIZE + MAGIC_BODY.len() + 2;
    for (at, b) in [
        (cstarts[2] as usize, CHUNK_TYPE_PADDING),
        (dc, CHUNK_TYPE_PADDING),
        (dc + 1, 9),
    ] {
        let mut bad = stream.clone();
        bad[at] = b;
        let e = entry_read(&ix, &bad, in_k(2), &app).unwrap_err();
        assert!(is_corrupt(partial(&e).1), "byte {at} set to {b:#x}: {e}");
    }
}

/// A dictionary only named by ID: seeks and reads into its streams need the application's, and
/// others don't; a read that stops at its missing dictionary leaves seeks going on (Go
/// `TestReadSeekerDict`, part 2).
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn seek_dict_from_app() {
    let (d_a, d_c) = (new_dict(1), new_dict(3));
    let (stream, want, starts, cstarts) = build(&[
        part(Some(&d_c), true, Level::Fastest),
        part(Some(&d_a), false, Level::Balanced),
        part(Some(&d_c), true, Level::Fastest),
        part(Some(&d_a), true, Level::Balanced),
    ]);
    let (idx, ix, offs) = index(&stream, &cstarts, &[0, 1, 2, 3]);
    index_decode(
        "C from the application",
        &stream,
        &idx,
        &want,
        &offs,
        &[d_c.clone(), d_a.clone()],
    );
    // Offsets past the first entry of a stream: before it, decoding starts at an entry of the
    // stream before.
    let mut rs = read_seeker(&stream, &idx, std::slice::from_ref(&d_a));
    let (in1, in3) = (starts[1] + 50000, starts[3] + 50000);
    for _ in 0..2 {
        let e = rs.read_at(&mut [0; 10], starts[0] + 5000).unwrap_err();
        assert!(is_missing(&e, d_c.id()), "{e}");
        seek_read(
            "after a missing dictionary",
            &mut rs,
            &want,
            &[in1, in3, starts[1] + (100 << 10)],
        );
    }
    // build_at reports the missing dictionary of the entry's stream before it decodes.
    let e = ReaderBuilder::new()
        .build_at(Cursor::new(&stream[..]), ix.clone(), starts[2] + 50000)
        .err()
        .unwrap();
    assert!(is_missing(&e, d_c.id()), "{e}");
    // A read into the next stream stops at its dictionary, and seeks go on.
    rs.seek(SeekFrom::Start(in1)).unwrap();
    let mut got = Vec::new();
    let e = rs.read_to_end(&mut got).unwrap_err();
    assert!(
        is_missing(&e, d_c.id()) && got == want[in1 as usize..starts[2] as usize],
        "{e}"
    );
    // Asking for the position at the end of the block before doesn't skip the dictionary: the
    // next read reports it again.
    assert_eq!(rs.stream_position().unwrap(), starts[2]);
    let e = rs.read(&mut [0; 10]).unwrap_err();
    assert!(
        is_missing(&e, d_c.id()),
        "read after asking for the position: {e}"
    );
    // A seek that fails leaves the reader stopped at the missing dictionary.
    assert!(rs.seek(SeekFrom::Start(want.len() as u64 + 1)).is_err());
    let e = rs.read(&mut [0; 10]).unwrap_err();
    assert!(is_missing(&e, d_c.id()), "read after a failed seek: {e}");
    seek_read(
        "after reading to a missing dictionary",
        &mut rs,
        &want,
        &[in3, in1],
    );
    // Without the application's dictionary, decoders from the entries stop at the missing one.
    index_decode(
        "C missing",
        &stream,
        &idx,
        &want,
        &[in1, in3],
        std::slice::from_ref(&d_a),
    );

    // decode_concurrent of a reader that started at an entry reports a missing dictionary (not a
    // corrupt stream) after reading to it, also after Read stopped there (Go's open item about
    // DecodeConcurrent after a missing dictionary).
    // At an entry, as decode_concurrent doesn't start inside a block.
    let e1 = ix.find_entry(in1).unwrap().uncompressed;
    let mut r = ReaderBuilder::new()
        .dicts([d_a.clone()])
        .build_at(Cursor::new(&stream[..]), ix.clone(), e1)
        .unwrap();
    let mut got = Vec::new();
    let e = r.decode_concurrent(&mut got, 3).unwrap_err();
    assert!(
        is_missing(&e, d_c.id()) && got == want[e1 as usize..starts[2] as usize],
        "{e}"
    );
    let e = r.decode_concurrent(io::sink(), 3).unwrap_err();
    assert!(is_missing(&e, d_c.id()), "decode_concurrent again: {e}");
    let mut r = ReaderBuilder::new()
        .dicts([d_a.clone()])
        .build_at(Cursor::new(&stream[..]), ix.clone(), in1)
        .unwrap();
    let e = r.read_to_end(&mut Vec::new()).unwrap_err();
    assert!(is_missing(&e, d_c.id()), "{e}");
    let e = r.decode_concurrent(io::sink(), 3).unwrap_err();
    assert!(
        is_missing(&e, d_c.id()),
        "decode_concurrent after Read: {e}"
    );

    // A stream embeds C without an entry, and a later one names it by ID: the index lists only
    // the streams of entries. The first stream fills the block estimate, so the short stream gets
    // no entry.
    let mut short = part(Some(&d_c), false, Level::Fastest);
    short.size = 10 << 10;
    let (stream, want, starts, cstarts) = build(&[
        part(None, false, Level::Balanced),
        short,
        part(Some(&d_c), true, Level::Smallest),
    ]);
    let (idx, _, offs) = index(&stream, &cstarts, &[0, 2]);
    index_decode(
        "C embedded without an entry",
        &stream,
        &idx,
        &want,
        &offs,
        std::slice::from_ref(&d_c),
    );
    // Starts in the stream that names C need the application's, also after the ReadSeeker read
    // the stream that embeds C.
    let mut rs = read_seeker(&stream, &idx, &[]);
    rs.read_exact_at(&mut [0; 5 << 10], starts[1] - 1000)
        .unwrap();
    let e = rs.read_at(&mut [0; 10], starts[2] + 50000).unwrap_err();
    assert!(is_missing(&e, d_c.id()), "C read before: {e}");
}

/// Alternating dictionaries, with empty streams and a stream without blocks, which the index
/// doesn't list; entries at the stream identifiers; the index of the writer (Go
/// `TestReadSeekerDict`, part 3).
#[test]
#[cfg_attr(miri, ignore = "reads the fixture zip")]
fn seek_dict_alternating() {
    let d_a = new_dict(1);
    let d_b = Fixtures::load().dict("L2");
    let no_blocks = [
        &make_dict_stream_header((32 << 10) + d_b.content_size(), false)[..],
        &chunk(CHUNK_TYPE_DICT, d_b.as_bytes()),
        &eof(0),
    ]
    .concat();
    let (a, a_want, _, ac) = build(&[
        part(Some(&d_a), false, Level::Smallest),
        part(Some(&d_b), true, Level::FastestSimd),
    ]);
    let (b, b_want, _, bc) = build(&[
        part(Some(&d_b), true, Level::Balanced),
        part(Some(&d_a), true, Level::BalancedSimd),
        part(None, false, Level::Fastest),
    ]);
    let empty = [CHUNK_TYPE_EOF, 0, 0, 0];
    let stream = [&a[..], &empty, &no_blocks, &b, &empty].concat();
    let want = [&a_want[..], &b_want].concat();
    let b_start = (a.len() + empty.len() + no_blocks.len()) as u64;
    let listed = [
        ac[0],
        ac[1],
        b_start + bc[0],
        b_start + bc[1],
        b_start + bc[2],
    ];
    let (idx, ix, offs) = index(&stream, &listed, &[0, 1, 2, 3, 4]);
    let app = [d_a.clone(), d_b.clone()];
    index_decode("alternating", &stream, &idx, &want, &offs, &app);

    // Entries at the stream identifiers, the first at 0, 0.
    let a_len = a_want.len() as u64;
    let at = [
        (0, 0),
        (ac[1], a_len - (200 << 10)),
        (b_start + bc[1], a_len + (200 << 10)),
        (b_start + bc[2], a_len + (400 << 10)),
    ];
    let at_idx = rebuild(&ix, &at, |_| {});
    let offs = [0, 5, a_len - (100 << 10), want.len() as u64 - 10];
    index_decode(
        "entries at identifiers",
        &stream,
        &at_idx,
        &want,
        &offs,
        &app,
    );

    // The index of the writer lists its stream, with the size of the dictionary chunk it wrote,
    // without the comment.
    let data = records(30, 3 << 20);
    let d_ac = d_a.with_comment("a comment").unwrap();
    for by_id in [false, true] {
        let s = {
            let mut w = super::MtWriterBuilder::new()
                .block_size(32 << 10)
                .concurrency(4)
                .append_index();
            w = if by_id {
                w.dict_by_id(d_ac.clone())
            } else {
                w.dict(d_ac.clone())
            };
            let mut w = w.build(Vec::new()).unwrap();
            w.encode_buffer(&data).unwrap();
            w.finish().unwrap()
        };
        let dicts = if by_id { vec![d_ac.clone()] } else { vec![] };
        let r = ReaderBuilder::new()
            .dicts(dicts)
            .build(Cursor::new(&s[..]))
            .unwrap();
        let mut rs = ReadSeeker::new(r).unwrap();
        let ix = rs.index();
        let st = ix.streams();
        assert_eq!(st.len(), 1, "by ID {by_id}");
        assert_eq!(
            st[0].identifier(),
            &make_dict_stream_header(32 << 10, false)[9..]
        );
        assert_eq!(st[0].dict_id(), Some(d_a.id()));
        let size = (!by_id).then(|| CHUNK_HEADER_SIZE + d_a.as_bytes().len());
        assert_eq!(st[0].dict_chunk_size(), size);
        assert!(ix.offsets().len() >= 3, "{} entries", ix.offsets().len());
        let offs: Vec<u64> = ix.offsets().iter().map(|e| e.uncompressed + 100).collect();
        seek_read("writer index", &mut rs, &data, &offs);
        if by_id {
            let mut rs = ReadSeeker::new(Reader::new(Cursor::new(&s[..]))).unwrap();
            let e = rs.read_at(&mut [0; 10], offs[1]).unwrap_err();
            assert!(
                is_missing(&e, d_a.id()),
                "writer index without the dictionary: {e}"
            );
        }
    }
}

/// A seek that skips from an entry into a later stream whose dictionary is missing leaves the
/// reader where it was (Go `TestReadSeekerSkipDictMissing`).
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn seek_skip_dict_missing() {
    let d = new_dict(1);
    let (a, b) = (records(2, 100 << 10), records(3, 100 << 10));
    let mut ca = Cfg::new(&d, 32 << 10);
    ca.dict = None;
    let mut cb = Cfg::new(&d, 32 << 10);
    cb.by_id = true;
    let stream = [ca.write(&a), cb.write(&b)].concat();
    let want = [&a[..], &b].concat();
    let idx = index_stream(&stream[..]).unwrap();
    let off = a.len() as u64 + 1000;
    for dicts in [vec![], vec![d.clone()]] {
        let mut rs = read_seeker(&stream, &idx, &dicts);
        let e = rs.index().find_entry(off).unwrap();
        assert!(e.uncompressed < a.len() as u64, "entry in the first stream");
        rs.seek(SeekFrom::Start(7)).unwrap();
        let res = rs.seek(SeekFrom::Start(off));
        let at = if dicts.is_empty() {
            let e = res.unwrap_err();
            assert!(is_missing(&e, d.id()), "{e}");
            7
        } else {
            res.unwrap()
        };
        let mut c = [0];
        rs.read_exact(&mut c).unwrap();
        assert_eq!(c[0], want[at as usize], "byte after the seek");
        assert_eq!(rs.stream_position().unwrap(), at + 1);
    }
}

/// A reader whose source can't go back after a seek read the start of a listed stream stays
/// stopped, as it would read on from there (Go `TestReadSeekerSeekBackFails`). Also when the seek
/// back was interrupted: callers such as `read_to_end` retry `Interrupted` forever.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn seek_back_fails() {
    let d = new_dict(1);
    let (a, b) = (records(2, 100 << 10), records(3, 100 << 10));
    let c = Cfg::new(&d, 32 << 10);
    let stream = [c.write(&a), c.write(&b)].concat();
    let idx = index_stream(&stream[..]).unwrap();
    for kind in [io::ErrorKind::Other, io::ErrorKind::Interrupted] {
        let src = FailSeekBack {
            c: Cursor::new(&stream),
            at: None,
            kind,
        };
        let mut rs = ReadSeeker::with_index(Reader::new(src), &idx).unwrap();
        rs.read_exact(&mut [0; 1000]).unwrap();
        let pos = rs.get_ref().c.position();
        rs.get_mut().at = Some(pos);
        assert!(rs.seek(SeekFrom::Start(a.len() as u64 + 1000)).is_err());
        let e = rs.read(&mut [0; 10]).unwrap_err();
        assert_eq!(e.to_string(), "seek failed");
        assert_ne!(e.kind(), io::ErrorKind::Interrupted, "{kind:?}");
    }
}

/// A reader that started at a listed entry reads on from there after a seek to an entry in the
/// data of a joined index that lists none, which fails without moving the source (Go
/// `TestReadSeekerLenientSeekFails`).
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn seek_lenient_fails() {
    let d = new_dict(1);
    let (a, b, c) = (
        records(2, 1500 << 10),
        records(3, 1500 << 10),
        records(4, 1500 << 10),
    );
    let cfg = Cfg::new(&d, 64 << 10);
    let listed = [cfg.write(&a), cfg.write(&b)].concat();
    let idx = index_stream(&listed[..]).unwrap();
    let mut w = super::WriterBuilder::new()
        .block_size(64 << 10)
        .append_index()
        .build(Vec::new())
        .unwrap();
    io::Write::write_all(&mut w, &c).unwrap();
    let file = [&listed[..], &idx, &w.finish().unwrap()].concat();
    let src = FailSeekBack {
        c: Cursor::new(&file),
        at: None,
        kind: io::ErrorKind::Other,
    };
    let mut rs = ReadSeeker::new(Reader::new(src)).unwrap();
    assert_eq!(rs.index().streams().len(), 2);
    rs.seek(SeekFrom::Start(1000)).unwrap();
    let off = (a.len() + b.len() + 1000) as u64;
    let e = rs.index().find_entry(off).unwrap();
    assert!(e.stream.is_none(), "an entry without a listed stream");
    rs.get_mut().at = Some(e.compressed);
    let err = rs.seek(SeekFrom::Start(off)).unwrap_err();
    assert_eq!(err.to_string(), "seek failed");
    let mut got = Vec::new();
    rs.read_to_end(&mut got)
        .unwrap_or_else(|e| panic!("read on after the failed seek: {e}"));
    assert!(
        got == [&a[..], &b, &c].concat()[1000..],
        "read on after the failed seek"
    );
}

/// A reader stopped at a missing dictionary stays stopped there after a seek that skips from an
/// entry into a stream whose dictionary is missing too (Go `TestReadSeekerStoppedDictMissing`).
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn seek_stopped_dict_missing() {
    let dicts = [new_dict(1), new_dict(2)];
    let (mut stream, mut sizes) = (Vec::new(), Vec::new());
    for (i, (n, d)) in [
        (96 << 10, None),
        (100 << 10, Some(&dicts[0])),
        (300 << 10, None),
        (1000, Some(&dicts[1])),
        (100 << 10, None),
    ]
    .into_iter()
    .enumerate()
    {
        let mut c = Cfg::new(&dicts[0], 32 << 10);
        (c.dict, c.by_id) = (d.cloned(), true);
        stream.extend(c.write(&records(10 + i as u64, n)));
        sizes.push(n as u64);
    }
    let idx = index_stream(&stream[..]).unwrap();
    let mut rs = read_seeker(&stream, &idx, &[]);
    let e = rs.read_to_end(&mut Vec::new()).unwrap_err();
    assert!(is_missing(&e, dicts[0].id()), "read: {e}");
    // The first stream is whole blocks, so an entry starts the second, where the seek back fails.
    assert_eq!(
        rs.index().find_entry(sizes[0]).unwrap().uncompressed,
        sizes[0]
    );
    // In the short stream, which the seek reaches from an entry before it.
    let off = sizes[0] + sizes[1] + sizes[2] + 500;
    let e = rs.index().find_entry(off).unwrap();
    assert!((sizes[0] + sizes[1]..sizes[0] + sizes[1] + sizes[2]).contains(&e.uncompressed));
    let e = rs.seek(SeekFrom::Start(off)).unwrap_err();
    assert!(is_missing(&e, dicts[1].id()), "seek: {e}");
    let e = rs.read(&mut [0; 10]).unwrap_err();
    assert!(is_missing(&e, dicts[0].id()), "read after the seek: {e}");
}

/// An error of the dictionary resolver of the kind `UnexpectedEof` stops a `ReadSeeker` as other
/// errors of the resolver do: a seek, also in the block read before it, returns it and reads
/// nothing (Go `TestReadSeekerResolverEOF`).
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn seek_resolver_eof() {
    let d = new_dict(1);
    let a = records(2, 100 << 10);
    let mut ca = Cfg::new(&d, 32 << 10);
    ca.dict = None;
    let mut cb = Cfg::new(&d, 32 << 10);
    cb.by_id = true;
    let stream = [ca.write(&a), cb.write(&records(3, 100 << 10))].concat();
    let idx = index_stream(&stream[..]).unwrap();
    let r = ReaderBuilder::new()
        .dict_resolver(|_| Err(io::Error::new(io::ErrorKind::UnexpectedEof, "fetching")))
        .build(Cursor::new(&stream[..]))
        .unwrap();
    let mut rs = ReadSeeker::with_index(r, &idx).unwrap();
    let mut got = Vec::new();
    let e = rs.read_to_end(&mut got).unwrap_err();
    assert!(e.to_string() == "fetching" && got == a, "{e}");
    for off in [-10, 0] {
        let e = rs.seek(SeekFrom::Current(off)).unwrap_err();
        assert_eq!(e.to_string(), "fetching", "seek({off})");
        let e = rs.read(&mut [0; 10]).unwrap_err();
        assert_eq!(e.to_string(), "fetching", "read after seek({off})");
    }
}

/// Readers reject a stream identifier where a MinLZ stream lacks its EOF chunk, as they do at the
/// end of the input (`SPEC.md` 4.6), also after a start at an index entry, unless the start
/// skipped the identifier and no output came before the next (Go
/// `TestReaderEOFBeforeIdentifier`).
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn eof_before_identifier() {
    let d = new_dict(1);
    let (a, b) = (records(2, 50 << 10), records(3, 50 << 10));
    let mut c = Cfg::new(&d, 32 << 10);
    c.dict = None;
    let plain = c.write(&a);
    let next = Cfg::new(&d, 32 << 10).write(&b);
    let with_dict = Cfg::new(&d, 32 << 10).write(&a);
    let no_eof = |s: &[u8], n: usize| {
        let e = s.len() - eof(n).len();
        assert_eq!(&s[e..], &eof(n)[..]);
        s[..e].to_vec()
    };
    // What a sidecar of a stream with a dictionary is, without its EOF chunk.
    let hdr = make_dict_stream_header(32 << 10, false);
    let sidecar = [&hdr[..], &remote_ref(hdr.len() as u64, 32 << 10)].concat();
    for (name, s) in [
        ("MinLZ", [no_eof(&plain, a.len()), next.clone()].concat()),
        (
            "dictionary",
            [no_eof(&with_dict, a.len()), next.clone()].concat(),
        ),
        ("sidecar", [&sidecar[..], &next].concat()),
    ] {
        check_err(name, &s, is_corrupt, ReaderBuilder::new);
        let e = index_stream(&s[..]).unwrap_err();
        assert_eq!(
            e.kind(),
            io::ErrorKind::InvalidData,
            "{name}: index_stream: {e}"
        );
    }
    // With the EOF chunks, all of them decode.
    let s = [&plain[..], &with_dict, &sidecar, &eof(0), &next].concat();
    let mut got = Vec::new();
    reader(&s, &[]).read_to_end(&mut got).unwrap();
    assert!(got == [&a[..], &a, &b].concat());
    for threads in [1, 2, 4] {
        let mut app = Vec::new();
        super::append_decompressed(&mut app, &s, None, threads, ReaderBuilder::new()).unwrap();
        assert!(app == got, "append_decompressed({threads})");
        let mut app = Vec::new();
        reader(&s, &[]).append_to(&mut app, None, threads).unwrap();
        assert!(app == got, "append_to({threads})");
    }

    // Started at an index entry in a block of the stream, which skipped its identifier, and at
    // the identifier.
    let mut c = Cfg::new(&d, 64 << 10);
    c.dict = None;
    let big = c.write(&records(4, 1500 << 10));
    let mut ix = Index::default();
    ix.load(&index_stream(&big[..]).unwrap()).unwrap();
    assert!(ix.offsets().len() >= 2);
    let big = no_eof(&big, 1500 << 10);
    let file = [&big[..], &next].concat();
    let ix = Arc::new(ix);
    for off in [ix.offsets()[1].uncompressed, 0] {
        let mut r = ReaderBuilder::new()
            .build_at(Cursor::new(&file[..]), ix.clone(), off)
            .unwrap();
        let e = r.read_to_end(&mut Vec::new()).unwrap_err();
        assert!(is_corrupt(&e), "from {off}: {e}");
        let mut r = ReaderBuilder::new()
            .build_at(Cursor::new(&file[..]), ix.clone(), off)
            .unwrap();
        let e = r.decode_concurrent(io::sink(), 2).unwrap_err();
        assert!(is_corrupt(&e), "from {off}, decode_concurrent: {e}");
    }
    // A start at an entry right before the next identifier, with no output in between, reads on
    // into the next stream.
    let mut at = Index::new();
    at.add(big.len() as u64, 1500 << 10).unwrap();
    let mut b2 = Vec::new();
    let total = (1500 << 10) + b.len() as u64;
    at.append_to(&mut b2, Some(total), Some(file.len() as u64))
        .unwrap();
    let mut at = Index::default();
    at.load(&b2).unwrap();
    let mut r = ReaderBuilder::new()
        .build_at(Cursor::new(&file[..]), at, 1500 << 10)
        .unwrap();
    let mut got = Vec::new();
    r.read_to_end(&mut got).unwrap();
    assert!(got == b, "the next stream");
}

/// `SPEC_DICT.md` 3.4 and A.3 for decoders that start at an entry: the start of the entry's stream
/// has its dictionary chunk, not the reference of a sidecar. From the entry on, they read as from
/// the start of the file, whatever the index lists at later positions: a dictionary chunk where
/// a sidecar has its reference, an empty stream, padding in place of its identifier, or the end
/// of the input (Go `TestReaderDictChunks`, its listed streams).
#[test]
#[cfg_attr(miri, ignore = "reads the fixture zip")]
fn listed_stream_starts() {
    let fx = Fixtures::load();
    let d = fx.dict("c4k");
    let dicts = std::slice::from_ref(&d);
    let (t3, src) = fx.block("c4k", 3, 16 << 10);
    let hdr = make_dict_stream_header(64 << 10, true).to_vec();
    let c3 = block_chunk(src, t3);
    let s1 = [&hdr[..], &dict_chunk(&d), &c3, &eof(src.len())].concat();
    let idc = id_chunk(&d);
    let two = [&s1[..], &hdr, &idc, &c3, &eof(src.len())].concat();
    let mut full = Index::default();
    full.load(&index_stream(&two[..]).unwrap()).unwrap();
    assert_eq!(full.streams().len(), 2);
    let last = *full.offsets().last().unwrap();
    assert!(last.compressed >= s1.len() as u64, "last entry {last:?}");
    // The index of the stream with a block, without the entry of the second.
    let first: Vec<(u64, u64)> = entries(&full)
        .into_iter()
        .filter(|&(c, _)| c < s1.len() as u64)
        .collect();
    let with = |streams: &[StreamInfo], comp: usize| {
        let mut t = Index::new();
        streams.iter().for_each(|s| t.list_stream(*s));
        for &(c, u) in &first {
            t.add(c, u).unwrap();
        }
        let mut b = Vec::new();
        t.append_to(&mut b, Some(src.len() as u64), Some(comp as u64))
            .unwrap();
        let mut ix = Index::default();
        ix.load(&b).unwrap();
        Arc::new(ix)
    };
    let full = Arc::new(full);
    // As long as the 0x22 chunk, so the block after it is where the index has it.
    let side_ref = chunk(
        CHUNK_TYPE_REMOTE_BLOCK_REF,
        &[0, 0x80, 0x80, 0x04, 0, 0, 0, 0],
    );
    for (c, ok) in [(&idc, true), (&side_ref, false)] {
        // Without blocks, which would fail after a reference anyway.
        let file = [&s1[..], &hdr, c, &eof(0)].concat();
        match entry_read(&full, &file, 0, dicts) {
            Ok(got) => assert!(got == src, "read on with chunk {:#x}", c[0]),
            Err(e) => panic!("read on with chunk {:#x}: {e}", c[0]),
        }
        let file = [&s1[..], &hdr, c, &c3, &eof(src.len())].concat();
        match entry_read(&full, &file, last.uncompressed, dicts) {
            Ok(got) => assert!(
                ok && got == src,
                "start in a listed stream with chunk {:#x}",
                c[0]
            ),
            Err(e) => assert!(
                !ok && is_corrupt(partial(&e).1),
                "start in a listed stream with chunk {:#x}: {e}",
                c[0]
            ),
        }
    }

    // The second stream listed as an empty stream without a dictionary.
    let plain = make_stream_header(64 << 10, true).to_vec();
    let listed = [
        full.streams()[0],
        StreamInfo::new(s1.len() as u64, &plain[9..]).unwrap(),
    ];
    let empty = [&plain[..], &eof(0)].concat();
    let ix = with(&listed, s1.len() + empty.len());
    let mut padded = plain.clone();
    padded[0] = CHUNK_TYPE_PADDING;
    for (name, file) in [
        ("identifier", [&s1[..], &empty].concat()),
        ("padding", [&s1[..], &padded, &eof(0)].concat()),
        (
            "padding, then a stream",
            [&s1[..], &padded, &eof(0), &empty].concat(),
        ),
        (
            "padding, then an EOF chunk",
            [&s1[..], &padded, &eof(0), &eof(0)].concat(),
        ),
        ("the end of the input", s1.clone()),
    ] {
        let r = || {
            ReaderBuilder::new()
                .dicts([d.clone()])
                .build_at(Cursor::new(&file[..]), ix.clone(), 0)
                .unwrap()
        };
        let res = [
            (
                "from the start",
                reader(&file, dicts).read_to_end(&mut Vec::new()).map(drop),
            ),
            ("Read", r().read_to_end(&mut Vec::new()).map(drop)),
            (
                "decode_concurrent",
                r().decode_concurrent(io::sink(), 2).map(drop),
            ),
            ("append_to", r().append_to(&mut Vec::new(), None, 2)),
            // A skip past the end fails at the end of the input.
            (
                "skip",
                r().skip(1 << 40).or_else(|e| match e.kind() {
                    io::ErrorKind::UnexpectedEof => Ok(()),
                    _ => Err(e),
                }),
            ),
        ];
        for (api, res) in res {
            res.unwrap_or_else(|e| panic!("listed empty stream, {name}: {api}: {e}"));
        }
    }
}

/// A reader that started at an entry reads on as a reader from the start of the file does,
/// whatever the index lists after the entry's stream (`SPEC_DICT.md` 3.4): the input that ends
/// where the index lists the next stream ends cleanly, and the input that ends inside that stream
/// is corrupt, after the same output.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn listed_stream_cut() {
    let c = Cfg::new(&new_dict(1), 32 << 10);
    let sa = c.write(&records(2, 100 << 10));
    let file = [&sa[..], &c.write(&records(3, 100 << 10))].concat();
    let mut ix = Index::default();
    ix.load(&index_stream(&file[..]).unwrap()).unwrap();
    assert_eq!(ix.streams()[1].offset(), sa.len() as u64);
    let e1 = ix.offsets()[1];
    assert!(e1.compressed < sa.len() as u64, "entry {e1:?}");
    let ix = Arc::new(ix);
    for (cut, ok) in [(sa.len(), true), (sa.len() + 100, false)] {
        let cut = &file[..cut];
        let mut want = Vec::new();
        let res = reader(cut, &[]).read_to_end(&mut want);
        assert_eq!(res.is_ok(), ok, "cut at {}, from the start", cut.len());
        // At entries: decode_concurrent refuses a reader in a decoded block.
        for off in [0, e1.uncompressed] {
            let r = || {
                ReaderBuilder::new()
                    .build_at(Cursor::new(cut), ix.clone(), off)
                    .unwrap()
            };
            let (mut read, mut conc) = (Vec::new(), Vec::new());
            let res = [
                ("Read", r().read_to_end(&mut read).map(drop)),
                (
                    "decode_concurrent",
                    r().decode_concurrent(&mut conc, 2).map(drop),
                ),
                // A skip past the end fails at the end of the input.
                (
                    "skip",
                    r().skip(1 << 40).or_else(|e| match e.kind() {
                        io::ErrorKind::UnexpectedEof => Ok(()),
                        _ => Err(e),
                    }),
                ),
            ];
            let tag = format!("cut at {}, from {off}", cut.len());
            for (api, res) in res {
                match res {
                    Ok(()) => assert!(ok, "{tag}, {api}: no error"),
                    Err(e) => assert!(!ok && is_corrupt(&e), "{tag}, {api}: {e}"),
                }
            }
            assert!(read == want[off as usize..], "{tag}, Read: output");
            assert!(
                conc == want[off as usize..],
                "{tag}, decode_concurrent: output"
            );
        }
    }
}

/// A listed stream whose identifier differs in a reserved bit is corrupt to a start in it
/// (`SPEC_DICT.md` A.3). A read on into it from a start in the data of an index that lists no
/// streams reads it as from the start of the file (Go `TestReadSeekerJoinIndexes`, "listed after
/// a lenient start").
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn listed_after_lenient_start() {
    let d = new_dict(1);
    let write = |dict: bool, data: &[u8]| {
        let mut b = super::WriterBuilder::new()
            .block_size(64 << 10)
            .append_index();
        if dict {
            b = b.dict(d.clone());
        }
        let mut w = b.build(Vec::new()).unwrap();
        io::Write::write_all(&mut w, data).unwrap();
        w.finish().unwrap()
    };
    let (a, b) = (records(2, 1500 << 10), records(3, 300 << 10));
    let first = write(false, &a);
    let mut file = [&first[..], &write(true, &b)].concat();
    file[first.len() + CHUNK_HEADER_SIZE + MAGIC_BODY.len()] ^= 0x10;
    let want = [&a[..], &b].concat();
    for off in [a.len() - 1000, a.len() + 1000] {
        let r = ReaderBuilder::new()
            .dicts([d.clone()])
            .build(Cursor::new(&file[..]))
            .unwrap();
        let mut rs = ReadSeeker::new(r).unwrap();
        let mut got = [0; 2000];
        match rs.read_exact_at(&mut got, off as u64) {
            Ok(()) => assert!(
                off < a.len() && got == want[off..][..2000],
                "read_at({off})"
            ),
            Err(e) => assert!(off > a.len() && is_corrupt(&e), "read_at({off}): {e}"),
        }
    }
}

/// Ports `TestReaderReadWholeBlocksDict`: `read` decodes MinLZ blocks that use the dictionary
/// straight into `p` when `p` holds them, with the content in place, and SIMD blocks that use it
/// after the content in the reader's buffer, and seeks back into a block that went into `p` find
/// its bytes.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn read_whole_blocks_dict() {
    const BS: usize = 16 << 10;
    let input: Vec<u8> = (0..12 * BS).map(|i| (i / 97 % 13) as u8).collect();
    let d = Dict::from_content(&input[..4 << 10], None).unwrap();
    let n = BS - d.content_size();
    for level in [
        Level::Fastest,
        Level::Balanced,
        Level::SuperFastSimd,
        Level::BalancedSimd,
    ] {
        let b = super::WriterBuilder::new().level(level).block_size(BS);
        let mut w = b.dict(d.clone()).append_index().build(Vec::new()).unwrap();
        io::Write::write_all(&mut w, &input).unwrap();
        let stream = w.finish().unwrap();
        let mut rs = ReadSeeker::new(Reader::new(Cursor::new(&stream))).unwrap();
        let (mut p, mut tmp) = (vec![0; BS], [0; 20]);
        let (mut got, mut blocks, mut direct) = (Vec::new(), 0, 0);
        loop {
            let k = rs.read(&mut p).unwrap();
            got.extend_from_slice(&p[..k]);
            if k == n {
                blocks += 1;
                if rs.reader.decoded.is_empty() {
                    direct += 1;
                    let pos = rs.seek(SeekFrom::Current(-20)).unwrap() as usize;
                    assert_eq!(pos, got.len() - 20, "{level:?}");
                    rs.read_exact(&mut tmp).unwrap();
                    assert!(tmp == input[pos..pos + 20], "{level:?}: read after seek");
                }
            }
            if k == 0 {
                break;
            }
        }
        assert!(got == input, "{level:?}: {} bytes", got.len());
        let want = if level.is_simd() { 0 } else { blocks };
        assert!(
            blocks >= input.len() / n && direct == want,
            "{level:?}: {direct} of {blocks} blocks read into p, want {want}"
        );
    }
}

/// Random seeks, reads, read_at, skips, buffered reads and append_to of a `ReadSeeker` over
/// streams with and without dictionaries, through indexes with every entry, every third, and
/// none, return what a decode from the start does, at the position the reader reports.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn seek_random_ops() {
    let (d1, d2) = (new_dict(1), new_dict(2));
    let (file, want, _, _) = build(&[
        part(None, false, Level::Balanced),
        part(Some(&d1), false, Level::Fastest),
        part(Some(&d2), true, Level::BalancedSimd),
        part(None, false, Level::SuperFastSimd),
    ]);
    let full = index_stream(&file[..]).unwrap();
    let mut ix = Index::default();
    ix.load(&full).unwrap();
    let e = entries(&ix);
    let thin: Vec<_> = e.iter().copied().step_by(3).collect();
    let total = want.len();
    let sizes = [1, 1000, (32 << 10) - 1, 32 << 10, 100 << 10];
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    };
    for idx in [
        full.clone(),
        rebuild(&ix, &thin, |_| {}),
        rebuild(&ix, &[], |_| {}),
    ] {
        let r = ReaderBuilder::new().dicts([d2.clone()]);
        let mut rs =
            ReadSeeker::with_index(r.build(Cursor::new(&file[..])).unwrap(), &idx).unwrap();
        let mut pos = 0;
        for step in 0..1000 {
            let (n, op) = (sizes[rnd(sizes.len())], rnd(6));
            let at = match rnd(3) {
                0 => rnd(total + 1),
                1 => pos,
                _ => rnd(total >> 15) << 15,
            };
            match op {
                0 => pos = rs.seek(SeekFrom::Start(at as u64)).unwrap() as usize,
                1 => {
                    let mut p = vec![0; n];
                    let k = rs.read(&mut p).unwrap();
                    assert!(
                        p[..k] == want[pos..pos + k] && (k > 0 || pos == total),
                        "{step}"
                    );
                    pos += k;
                }
                2 => {
                    let mut p = vec![0; n];
                    let k = rs.read_at(&mut p, at as u64).unwrap();
                    assert!(
                        k == n.min(total - at) && p[..k] == want[at..at + k],
                        "{step}"
                    );
                    pos = at + k;
                }
                3 => {
                    let k = rnd(total - pos + 1);
                    rs.reader.skip(k as u64).unwrap();
                    pos += k;
                }
                4 => {
                    let b = rs.reader.fill_buf().unwrap();
                    assert!(*b == want[pos..pos + b.len()], "{step}");
                    let k = rnd(b.len() + 1);
                    rs.reader.consume(k);
                    pos += k;
                }
                _ if rs.reader.decoded_pos == rs.reader.decoded.len() => {
                    let mut v = Vec::new();
                    rs.reader.append_to(&mut v, None, 2).unwrap();
                    assert!(v == want[pos..], "{step}");
                    pos = total;
                }
                _ => {}
            }
            assert_eq!(rs.reader.current_offset() as usize, pos, "{step}");
        }
    }
}

/// A seek of a reader that has not read from its source goes through the index, also when the
/// reader reads without a stream identifier: the source may be anywhere.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn seek_before_read_ignore_stream_id() {
    let data = records(5, 100 << 10);
    let mut w = super::WriterBuilder::new()
        .block_size(32 << 10)
        .append_index()
        .build(Vec::new())
        .unwrap();
    io::Write::write_all(&mut w, &data).unwrap();
    let s = w.finish().unwrap();
    // The second block.
    let id = CHUNK_HEADER_SIZE + read_chunk_len(&s[1..]);
    let at = id + CHUNK_HEADER_SIZE + read_chunk_len(&s[id + 1..]);
    for b in [
        ReaderBuilder::new(),
        ReaderBuilder::new().ignore_stream_id(),
    ] {
        let mut c = Cursor::new(&s[..]);
        c.set_position(at as u64);
        let mut rs = ReadSeeker::new(b.build(c).unwrap()).unwrap();
        assert_eq!(rs.seek(SeekFrom::Start(0)).unwrap(), 0);
        let mut got = [0; 100];
        rs.read_exact(&mut got).unwrap();
        assert!(got == data[..100]);
    }
}

/// The index that `load_stream` joins from indexes that list streams, and maybe ones that list
/// none, is stored with `append_to` so that it loads and starts decode at each entry as the joined
/// index does, or not at all.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn joined_index_append_to() {
    let d = new_dict(1);
    let write = |dict: bool, data: &[u8]| {
        let mut b = super::WriterBuilder::new()
            .block_size(64 << 10)
            .append_index();
        if dict {
            b = b.dict(d.clone());
        }
        let mut w = b.build(Vec::new()).unwrap();
        io::Write::write_all(&mut w, data).unwrap();
        w.finish().unwrap()
    };
    let (a, b) = (records(2, 1500 << 10), records(3, 1500 << 10));
    let want = [&a[..], &b].concat();
    for (dicts, stores) in [
        ([false, true], false),
        ([true, false], false),
        ([true, true], true),
    ] {
        let file = [write(dicts[0], &a), write(dicts[1], &b)].concat();
        let mut joined = Index::default();
        joined.load_stream(&mut Cursor::new(&file[..])).unwrap();
        let mut buf = Vec::new();
        let (tu, tc) = (joined.total_uncompressed(), joined.total_compressed());
        if let Err(e) = joined.clone().append_to(&mut buf, tu, tc) {
            assert!(
                !stores && e.kind() == io::ErrorKind::InvalidData,
                "{dicts:?}: {e}"
            );
            assert!(buf.is_empty(), "{dicts:?}");
            continue;
        }
        let mut back = Index::default();
        back.load(&buf)
            .unwrap_or_else(|e| panic!("{dicts:?}: load: {e}"));
        let back = Arc::new(back);
        for e in back.offsets() {
            let got = entry_read(&back, &file, e.uncompressed, &[])
                .unwrap_or_else(|err| panic!("{dicts:?}: from {e:?}: {err}"));
            assert!(got == want[e.uncompressed as usize..]);
        }
    }
}
