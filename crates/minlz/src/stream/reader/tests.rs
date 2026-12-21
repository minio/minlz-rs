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

use std::io::{self, BufRead, Cursor, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::Error as BlockError;
use crate::block;
use crate::stream::crc::masked_crc32c;
use crate::stream::format::{
    CHECKSUM_SIZE, CHUNK_HEADER_SIZE, CHUNK_TYPE_EOF, CHUNK_TYPE_MINLZ_COMPRESSED_DATA,
    CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC, CHUNK_TYPE_MINLZ_SIMD, CHUNK_TYPE_PADDING,
    CHUNK_TYPE_UNCOMPRESSED_DATA, DEFAULT_BLOCK_SIZE, MAGIC_BODY, MAGIC_BODY_LEN, MAX_BLOCK_SIZE,
    MAX_STREAM_ID_LEN, STREAM_FLAG_SIMD, get_uvarint, make_stream_header, put_uvarint,
    read_chunk_len,
};
use crate::stream::{
    Error, MIN_USER_NON_SKIPPABLE_CHUNK, MIN_USER_SKIPPABLE_CHUNK, MtWriterBuilder, ReadSeeker,
    Reader, ReaderBuilder, WriterBuilder, append_decompressed,
};

// -------------------- builders --------------------

fn push_chunk(out: &mut Vec<u8>, chunk_type: u8, payload: &[u8]) {
    let len = payload.len();
    assert!(len < 1 << 24);
    out.push(chunk_type);
    out.push(len as u8);
    out.push((len >> 8) as u8);
    out.push((len >> 16) as u8);
    out.extend_from_slice(payload);
}

fn push_eof(out: &mut Vec<u8>, total_uncompressed: u64) {
    let mut varint = [0u8; 10];
    let n = put_uvarint(&mut varint, total_uncompressed);
    push_chunk(out, CHUNK_TYPE_EOF, &varint[..n]);
}

fn push_uncompressed_block(out: &mut Vec<u8>, payload: &[u8]) {
    let mut body = Vec::with_capacity(CHECKSUM_SIZE + payload.len());
    body.extend_from_slice(&masked_crc32c(payload).to_le_bytes());
    body.extend_from_slice(payload);
    push_chunk(out, CHUNK_TYPE_UNCOMPRESSED_DATA, &body);
}

fn push_minlz_block(out: &mut Vec<u8>, payload: &[u8]) {
    let mut chunk_body = Vec::new();
    let opts = block::EncodeOptions::new();
    let n = block::encode_chunk_body(&mut chunk_body, 0, payload, block::Level::Balanced, &opts)
        .expect("encode");
    assert!(n > 0, "test payload should compress");
    chunk_body.truncate(n);
    let mut body = Vec::with_capacity(CHECKSUM_SIZE + chunk_body.len());
    body.extend_from_slice(&masked_crc32c(payload).to_le_bytes());
    body.extend_from_slice(&chunk_body);
    push_chunk(out, CHUNK_TYPE_MINLZ_COMPRESSED_DATA, &body);
}

fn build_stream(blocks: &[&[u8]]) -> Vec<u8> {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    let mut total = 0u64;
    for b in blocks {
        push_minlz_block(&mut s, b);
        total += b.len() as u64;
    }
    push_eof(&mut s, total);
    s
}

fn build_stream_uncompressed(blocks: &[&[u8]]) -> Vec<u8> {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    let mut total = 0u64;
    for b in blocks {
        push_uncompressed_block(&mut s, b);
        total += b.len() as u64;
    }
    push_eof(&mut s, total);
    s
}

fn decode_to_end<R: Read>(mut r: R) -> io::Result<Vec<u8>> {
    let mut v = Vec::new();
    r.read_to_end(&mut v)?;
    Ok(v)
}

// -------------------- core round-trip --------------------

#[test]
fn empty_stream_decodes_to_empty() {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    push_eof(&mut s, 0);
    let got = decode_to_end(Reader::new(Cursor::new(&s))).unwrap();
    assert!(got.is_empty());
}

#[test]
fn single_uncompressed_block() {
    let payload = b"Hello, MinLZ!".to_vec();
    let s = build_stream_uncompressed(&[&payload]);
    let got = decode_to_end(Reader::new(Cursor::new(&s))).unwrap();
    assert_eq!(got, payload);
}

#[test]
fn single_compressed_block() {
    // A highly-compressible payload.
    let payload = b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_vec();
    let s = build_stream(&[&payload]);
    let got = decode_to_end(Reader::new(Cursor::new(&s))).unwrap();
    assert_eq!(got, payload);
}

#[test]
fn multi_block_round_trip() {
    let payloads: Vec<Vec<u8>> = (0..4)
        .map(|i| {
            let mut v = Vec::new();
            for j in 0..200 {
                v.extend_from_slice(format!("block{i}-line{j}\n").as_bytes());
            }
            v
        })
        .collect();
    let refs: Vec<&[u8]> = payloads.iter().map(|v| v.as_slice()).collect();
    let s = build_stream(&refs);
    let got = decode_to_end(Reader::new(Cursor::new(&s))).unwrap();
    let expected: Vec<u8> = payloads.into_iter().flatten().collect();
    assert_eq!(got, expected);
}

// -------------------- error paths --------------------

#[test]
fn rejects_truncated_stream_header() {
    let s = b"\xff\x06\x00\x00MinL"; // 9 bytes, magic short by 1
    let err = Reader::new(Cursor::new(&s[..]))
        .read(&mut [0u8; 1])
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn rejects_wrong_magic() {
    let mut s = Vec::new();
    s.extend_from_slice(&[0xff, 0x06, 0x00, 0x00]);
    s.extend_from_slice(b"sNaPpY"); // Snappy magic
    let err = Reader::new(Cursor::new(&s))
        .read(&mut [0u8; 1])
        .unwrap_err();
    // Snappy fallback is out of scope -> Unsupported -> InvalidData.
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn rejects_data_before_header() {
    // Uncompressed-data chunk with no preceding stream identifier.
    let mut s = Vec::new();
    push_uncompressed_block(&mut s, b"oops");
    let err = Reader::new(Cursor::new(&s))
        .read(&mut [0u8; 1])
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn rejects_bad_crc() {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    // Hand-write an uncompressed chunk with a deliberately wrong checksum.
    let payload = b"abcde";
    let bad_crc = 0xdeadbeef_u32;
    let mut body = Vec::new();
    body.extend_from_slice(&bad_crc.to_le_bytes());
    body.extend_from_slice(payload);
    push_chunk(&mut s, CHUNK_TYPE_UNCOMPRESSED_DATA, &body);
    push_eof(&mut s, payload.len() as u64);
    let err = Reader::new(Cursor::new(&s))
        .read(&mut [0u8; 8])
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn ignore_crc_skips_check() {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    let payload = b"abcde";
    let bad_crc = 0xdeadbeef_u32;
    let mut body = Vec::new();
    body.extend_from_slice(&bad_crc.to_le_bytes());
    body.extend_from_slice(payload);
    push_chunk(&mut s, CHUNK_TYPE_UNCOMPRESSED_DATA, &body);
    push_eof(&mut s, payload.len() as u64);
    let got = decode_to_end(
        ReaderBuilder::new()
            .ignore_crc()
            .build(Cursor::new(&s))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(got, payload);
}

#[test]
fn eof_with_wrong_total_size() {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    push_uncompressed_block(&mut s, b"hello");
    // EOF declares 100 bytes; we wrote 5.
    push_eof(&mut s, 100);
    let mut buf = Vec::new();
    let err = Reader::new(Cursor::new(&s))
        .read_to_end(&mut buf)
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn reserved_unskippable_errors() {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    push_chunk(&mut s, 0x04, b"dummy"); // reserved unskippable
    let err = Reader::new(Cursor::new(&s))
        .read(&mut [0u8; 1])
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn user_non_skippable_without_callback_errors() {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    push_chunk(&mut s, 0xc0, b"unskippable"); // user non-skippable
    let err = Reader::new(Cursor::new(&s))
        .read(&mut [0u8; 1])
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

/// Fails once with `kind` when it reaches `fail_at`, then serves the rest.
struct FailOnce<'a> {
    data: &'a [u8],
    pos: usize,
    fail_at: usize,
    kind: io::ErrorKind,
    failed: bool,
}

impl Read for FailOnce<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if !self.failed && self.pos == self.fail_at {
            self.failed = true;
            return Err(io::Error::new(self.kind, std::fmt::Error));
        }
        let end = if self.failed {
            self.data.len()
        } else {
            self.fail_at
        };
        let n = buf.len().min(end - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

impl Seek for FailOnce<'_> {
    fn seek(&mut self, _: SeekFrom) -> io::Result<u64> {
        unreachable!("seeks within the decoded block do no source I/O")
    }
}

/// A chunk header read that fails part-way must keep failing: a retry would
/// parse the next header from the wrong offset.
#[test]
fn header_read_errors_are_sticky() {
    let payload: Vec<u8> = (0..10_000u32).map(|i| (i * 7) as u8).collect();
    let s = build_multi_block_stream(&payload, 4 << 10);
    // Stream identifier (10 bytes), then the first chunk's header and body.
    let first_len = s[11] as usize | (s[12] as usize) << 8 | (s[13] as usize) << 16;
    let fail_at = 10 + 4 + first_len + 2;
    for skip in [false, true] {
        let inner = FailOnce {
            data: &s,
            pos: 0,
            fail_at,
            kind: io::ErrorKind::TimedOut,
            failed: false,
        };
        let mut r = Reader::new(inner);
        let mut buf = vec![0u8; 4096];
        let err = if skip {
            r.skip(4096 + 10).unwrap_err()
        } else {
            r.read_exact(&mut buf).unwrap();
            r.read(&mut buf).unwrap_err()
        };
        assert_eq!(err.kind(), io::ErrorKind::TimedOut, "skip={skip}");
        assert!(
            err.get_ref().is_some_and(|e| e.is::<std::fmt::Error>()),
            "skip={skip}: first error keeps its payload"
        );
        let err = r.read(&mut buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut, "skip={skip}: retry");
    }

    // An `UnexpectedEof` from the source is corruption, as in a chunk body.
    // Seeking clears a sticky `UnexpectedEof` without moving the source, so
    // a read after a seek within the block would resume mid-header.
    let idx = crate::index::index_stream(&s[..]).unwrap();
    let inner = FailOnce {
        data: &s,
        pos: 0,
        fail_at,
        kind: io::ErrorKind::UnexpectedEof,
        failed: false,
    };
    let mut rs = ReadSeeker::with_index(Reader::new(inner), &idx).unwrap();
    let mut buf = vec![0u8; 4096];
    rs.read_exact(&mut buf).unwrap();
    let err = rs.read(&mut buf).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    let err = rs.seek(SeekFrom::Start(0)).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData, "seek");
    let err = rs.read(&mut buf).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData, "read after seek");

    // A truncated header after a complete stream must not turn into a
    // clean EOF on retry.
    let t = [&s[..], &[0xff, 0x06]].concat();
    let mut r = Reader::new(Cursor::new(&t));
    let err = r.read_to_end(&mut Vec::new()).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    let err = r.read(&mut [0u8; 1]).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    let mut r = Reader::new(Cursor::new(&t));
    let err = r.skip(payload.len() as u64 + 1).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData, "skip");
    let err = r.read(&mut [0u8; 1]).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData, "read after skip");
}

// -------------------- skippables --------------------

#[test]
fn padding_is_silently_skipped() {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    push_chunk(&mut s, CHUNK_TYPE_PADDING, &[0u8; 32]);
    let payload = b"after-pad";
    push_uncompressed_block(&mut s, payload);
    push_chunk(&mut s, CHUNK_TYPE_PADDING, &[0u8; 16]);
    push_eof(&mut s, payload.len() as u64);
    let got = decode_to_end(Reader::new(Cursor::new(&s))).unwrap();
    assert_eq!(got, payload);
}

#[test]
fn reserved_skippable_is_silently_skipped() {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    push_chunk(&mut s, 0x55, b"reserved"); // in 0x40..=0x7f
    let payload = b"after-skip";
    push_uncompressed_block(&mut s, payload);
    push_eof(&mut s, payload.len() as u64);
    let got = decode_to_end(Reader::new(Cursor::new(&s))).unwrap();
    assert_eq!(got, payload);
}

#[test]
fn user_skippable_without_callback_is_skipped() {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    push_chunk(&mut s, 0x80, b"user-meta");
    let payload = b"data";
    push_uncompressed_block(&mut s, payload);
    push_eof(&mut s, payload.len() as u64);
    let got = decode_to_end(Reader::new(Cursor::new(&s))).unwrap();
    assert_eq!(got, payload);
}

#[test]
fn user_chunk_callback_receives_payload() {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    push_chunk(&mut s, 0x80, b"hello-user");
    push_chunk(&mut s, 0xc0, b"non-skippable-data");
    let payload = b"data";
    push_uncompressed_block(&mut s, payload);
    push_eof(&mut s, payload.len() as u64);

    type Seen = Arc<Mutex<Vec<(u8, Vec<u8>)>>>;
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    let seen2 = seen.clone();
    let seen3 = seen.clone();
    let reader = ReaderBuilder::new()
        .user_chunk_callback(0x80, move |id, body| {
            seen2.lock().unwrap().push((id, body.to_vec()));
            Ok(())
        })
        .user_chunk_callback(0xc0, move |id, body| {
            seen3.lock().unwrap().push((id, body.to_vec()));
            Ok(())
        })
        .build(Cursor::new(&s))
        .unwrap();
    let got = decode_to_end(reader).unwrap();
    assert_eq!(got, payload);
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0], (0x80, b"hello-user".to_vec()));
    assert_eq!(seen[1], (0xc0, b"non-skippable-data".to_vec()));
}

#[test]
fn user_chunk_callback_error_aborts_decode() {
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    push_chunk(&mut s, 0x80, b"trigger");
    push_uncompressed_block(&mut s, b"unreachable");
    push_eof(&mut s, 11);
    let reader = ReaderBuilder::new()
        .user_chunk_callback(0x80, |_, _| Err(io::Error::other("denied")))
        .build(Cursor::new(&s))
        .unwrap();
    let mut buf = Vec::new();
    let err = { reader }.read_to_end(&mut buf).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::Other);
}

/// Ports `TestUserChunkCBTruncated` (Go 32eb41f, minio/minlz#112): a user chunk cut short after
/// an EOF chunk, where no missing EOF chunk catches it, is corrupt in every reader, with a
/// callback for it or without. Unlike Go's, Rust callbacks get the whole chunk, so the callback
/// of a chunk cut short isn't called.
#[test]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn user_chunk_cb_truncated() {
    let mut w = WriterBuilder::new().build(Vec::new()).unwrap();
    w.write_all(b"some data").unwrap();
    let stream = w.finish().unwrap();
    let chunk = [&[MIN_USER_SKIPPABLE_CHUNK, 100, 0, 0][..], &[b'm'; 100]].concat();
    let called = Arc::new(AtomicBool::new(false));
    let builder = |cb: bool| {
        let b = ReaderBuilder::new();
        if !cb {
            return b;
        }
        let called = called.clone();
        b.user_chunk_callback(MIN_USER_SKIPPABLE_CHUNK, move |_, _| {
            called.store(true, Ordering::Relaxed);
            Ok(())
        })
    };
    for cut in [50, 5] {
        let s = [&stream[..], &chunk[..4 + cut]].concat();
        for cb in [false, true] {
            let r = || builder(cb).build(&s[..]).unwrap();
            for (op, res) in [
                ("read", r().read_to_end(&mut Vec::new()).map(drop)),
                ("skip", r().skip(10)),
                (
                    "decode_concurrent",
                    r().decode_concurrent(io::sink(), 2).map(drop),
                ),
                ("append_to", r().append_to(&mut Vec::new(), None, 2)),
                (
                    "append_decompressed",
                    append_decompressed(&mut Vec::new(), &s, None, 2, builder(cb)),
                ),
            ] {
                let e = res.expect_err(op);
                assert!(is_corrupt(&e), "{op} (cut {cut}, callback {cb}): {e}");
                assert!(!called.load(Ordering::Relaxed), "{op} (cut {cut}): called");
            }
        }
    }
    // With the chunk complete, reading continues into the next stream.
    let s = [&stream[..], &chunk, &stream].concat();
    let mut got = Vec::new();
    builder(true)
        .build(&s[..])
        .unwrap()
        .read_to_end(&mut got)
        .unwrap();
    assert!(got == b"some datasome data" && called.load(Ordering::Relaxed));
}

/// Readers stop at a non-skippable user chunk outside a stream, also with a callback, while they
/// read a skippable chunk after an EOF chunk, and a non-skippable user chunk with a callback in a
/// stream. `index_stream` has no callbacks, so it stops at a non-skippable user chunk anywhere.
/// Before the first stream identifier, every decoder stops at any chunk but an EOF chunk (Go
/// `TestNonSkippableUserChunk`).
#[test]
#[cfg_attr(miri, ignore = "16 MiB index_stream buffers are slow under miri")]
fn non_skippable_user_chunk() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let (skippable, non_skippable) = (MIN_USER_SKIPPABLE_CHUNK, MIN_USER_NON_SKIPPABLE_CHUNK);
    let data = seek_test_data(64 << 10, 1);
    let a = write_stream(&data, WriterBuilder::new());
    let mut w = WriterBuilder::new().build(Vec::new()).unwrap();
    w.write_all(&data).unwrap();
    w.add_user_chunk(non_skippable, b"chunk").unwrap();
    let in_stream = w.finish().unwrap();
    let chunk = |id: u8| [id, 1, 0, 0, 0];
    let builder = || {
        ReaderBuilder::new()
            .user_chunk_callback(skippable, |_, _| Ok(()))
            .user_chunk_callback(non_skippable, |_, _| Ok(()))
    };
    let reader = |s: &[u8]| builder().build(Cursor::new(s.to_vec())).unwrap();
    let want = data.repeat(2);
    // Whether readers with callbacks read the stream, and the error of index_stream.
    for (name, s, read, index) in [
        (
            "non-skippable in a stream",
            [&in_stream[..], &a].concat(),
            true,
            Some(Unsupported),
        ),
        (
            "skippable after EOF",
            [&a[..], &chunk(skippable), &a].concat(),
            true,
            None,
        ),
        (
            "non-skippable after EOF",
            [&a[..], &chunk(non_skippable), &a].concat(),
            false,
            Some(InvalidData),
        ),
        (
            "non-skippable first",
            [&chunk(non_skippable)[..], &a].concat(),
            false,
            Some(InvalidData),
        ),
        (
            "skippable first",
            [&chunk(skippable)[..], &a].concat(),
            false,
            Some(InvalidData),
        ),
        (
            "padding first",
            [&chunk(CHUNK_TYPE_PADDING)[..], &a].concat(),
            false,
            Some(InvalidData),
        ),
    ] {
        let e = crate::index::index_stream(&s[..]).err();
        assert_eq!(e.map(|e| e.kind()), index, "{name}: index_stream");
        let mut got = Vec::new();
        let read_all = reader(&s[..]).read_to_end(&mut got).map(|_| got);
        let conc = reader(&s[..])
            .decode_concurrent(Vec::new(), 2)
            .map(|c| c.writer);
        let mut app = Vec::new();
        let app = reader(&s[..]).append_to(&mut app, None, 2).map(|()| app);
        let mut dec = Vec::new();
        let dec =
            crate::stream::append_decompressed(&mut dec, &s, None, 2, builder()).map(|()| dec);
        // A skip of all the output leaves nothing to read.
        let mut r = reader(&s[..]);
        let skip = r.skip(want.len() as u64).and_then(|()| {
            let mut rest = want.clone();
            r.read_to_end(&mut rest).map(|_| rest)
        });
        for (api, res) in [
            ("Read", read_all),
            ("decode_concurrent", conc),
            ("append_to", app),
            ("append_decompressed", dec),
            ("skip", skip),
        ] {
            match res {
                Ok(got) => assert!(read && got == want, "{name}, {api}: {} bytes", got.len()),
                Err(e) => assert!(!read && is_corrupt(&e), "{name}, {api}: {e}"),
            }
        }
    }
}

// -------------------- options --------------------

#[test]
fn ignore_stream_id_allows_starting_mid_stream() {
    let mut s = Vec::new();
    push_uncompressed_block(&mut s, b"abc");
    // No EOF — but ignore_stream_id also disables EOF check, so we still
    // need a trailing EOF chunk; the reader returns its bytes and then
    // gracefully ends at the underlying EOF only if the EOF chunk was seen.
    // Add one with non-matching total — should be tolerated.
    push_eof(&mut s, 999);
    let got = decode_to_end(
        ReaderBuilder::new()
            .ignore_stream_id()
            .build(Cursor::new(&s))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(got, b"abc");
}

#[test]
fn max_block_size_rejects_oversized() {
    // Build a stream identifier declaring a small block size but follow with
    // an uncompressed block that exceeds the reader's option ceiling.
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(crate::stream::MIN_BLOCK_SIZE, false));
    // Reader's option is 4 KiB. Write an 8 KiB uncompressed block.
    push_uncompressed_block(&mut s, &vec![0u8; 8 << 10]);
    let err = ReaderBuilder::new()
        .max_block_size(crate::stream::MIN_BLOCK_SIZE)
        .build(Cursor::new(&s))
        .unwrap()
        .read(&mut [0u8; 4])
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn block_start_advances() {
    let payloads: [&[u8]; 3] = [b"AAA", b"BBBB", b"CCCCC"];
    let s = build_stream_uncompressed(&payloads);
    let mut reader = Reader::new(Cursor::new(&s));
    let mut buf = [0u8; 1];
    // First read: drains the first block, block_start moves to 0 (still
    // current block).
    reader.read_exact(&mut buf).unwrap();
    assert_eq!(buf[0], b'A');
    assert_eq!(reader.block_start(), 0);
    // Drain to the end of block 1: 2 more bytes in current block, then
    // reading more pulls block 2.
    let mut rest = [0u8; 2];
    reader.read_exact(&mut rest).unwrap();
    assert_eq!(&rest, b"AA");
    // Trigger advance to block 2.
    reader.read_exact(&mut buf).unwrap();
    assert_eq!(buf[0], b'B');
    assert_eq!(reader.block_start(), 3);
}

// -------------------- concatenation --------------------

#[test]
fn concatenated_streams() {
    let mut s = build_stream_uncompressed(&[b"first"]);
    s.extend_from_slice(&build_stream_uncompressed(&[b"second"]));
    let got = decode_to_end(Reader::new(Cursor::new(&s))).unwrap();
    assert_eq!(got, b"firstsecond");
}

#[test]
fn extra_bytes_after_eof_errors() {
    let mut s = build_stream_uncompressed(&[b"hello"]);
    // Append a truncated 4-byte header that isn't a valid stream identifier
    // and isn't EOF / stream-id of a follow-up stream.
    s.extend_from_slice(&[0x10, 0x00, 0x00, 0x00]); // reserved unskippable
    let err = Reader::new(Cursor::new(&s))
        .read_to_end(&mut Vec::new())
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

// -------------------- reset --------------------

#[test]
fn reset_reuses_state() {
    let s1 = build_stream_uncompressed(&[b"first"]);
    let s2 = build_stream_uncompressed(&[b"second"]);
    let mut reader = Reader::new(Cursor::new(&s1[..]));
    let mut out = Vec::new();
    reader.read_to_end(&mut out).unwrap();
    assert_eq!(out, b"first");

    reader.reset(Cursor::new(&s2[..]));
    let mut out = Vec::new();
    reader.read_to_end(&mut out).unwrap();
    assert_eq!(out, b"second");
}

// -------------------- fuzz regressions --------------------

/// Crash inputs found by `cargo fuzz run stream_decode_arbitrary` on
/// 2026-05-27.  Pre-fix root cause: `block::decoded_len_chunk_body`
/// returned `0` for the literal-inline sentinel (`varint(dlen) = 0`),
/// which then tripped `debug_assert_eq!(self.decoded.len(), dlen)` in
/// `handle_compressed_chunk`.  The decoder must accept these without
/// panicking and either return `Ok` or `Err`.
#[test]
fn fuzz_crashes_2026_05_27_do_not_panic() {
    use std::io::BufRead;
    let crashes: &[&[u8]] = &[
        &[
            0xff, 0x06, 0x00, 0x00, b'M', b'i', b'n', b'L', b'z', 0x00, 0x02, 0x06, 0x00, 0x00,
            0x02, 0x00, 0xff, 0x0f, 0x00, b'M', b'i', b'n', b'L', b'z', 0x00, 0x40, 0x00, 0x00,
            0x00, 0xff, 0x06, 0x30, 0x86, 0x00, b'M', b'i', b'n', b'L', b'z', 0x00, 0x01, 0x00,
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc6, 0xc6,
        ],
        &[
            0xff, 0x06, 0x00, 0x00, b'M', b'i', b'n', b'L', b'z', 0x29, 0x03, 0x0a, 0x00, 0x00,
            0x00, 0xf5, 0xb8, 0x03, 0x00, 0x06, 0x00, 0x00, b'M', b'i', b'n', b'L', b'z', 0x29,
            0x03, 0x0a, 0x00, 0x00, 0x00, 0xf5, 0xb8, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00,
        ],
        &[
            0xff, 0x06, 0x00, 0x00, b'M', b'i', b'n', b'L', b'z', 0x04, 0x02, 0x06, 0x00, 0x00,
            b'M', b'i', b'n', b'L', 0x00, 0x80, 0x00, 0x20, 0x09, 0x00, 0x00, 0xe8, 0xff, 0xff,
            0xff, 0xff, 0xfe, 0xa1, 0xb1, 0x3a, b'z', 0x04, 0x02, 0x00, 0xc6, 0x00, 0xc6, 0x86,
        ],
        &{
            let mut v = vec![
                0xff, 0x06, 0x00, 0x00, b'M', b'i', b'n', b'L', b'z', 0x00, 0x03, 0x3c, 0x00, 0x00,
                0x00, 0x00, 0x3c, 0x00, 0x00, 0x00,
            ];
            v.extend(std::iter::repeat_n(0u8, 140));
            v
        },
        &[
            0x41, 0x00, 0x00, 0x00, 0xbd, 0x00, 0x00, 0x00, 0x41, 0x00, 0x00, 0x00, 0xff, 0x06,
            0x00, 0x00, b'M', b'i', b'n', b'L', b'z', 0x00, 0x03, 0x3c, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0xc4, 0x00, 0x01, 0x00, 0xc6, 0xbd, 0x00, 0x00, 0x00, 0xbd, 0x00,
            0x00, 0x00, 0xbd, 0x00, 0x00, 0x00, 0xbd, 0x00, 0x00, 0x00, 0x41, 0x00, 0x00, 0x00,
            0xbd, 0x00, 0x00, 0x00, 0xbd, 0x00, 0x00, 0x00, 0x41, 0x00, 0x00, 0x00, 0x8f, 0x00,
            0x00, 0x00, 0xbd, 0x00, 0x00, 0x00, 0xbd, 0x00, 0x00, 0x00, 0xbd, 0x00, 0x00, 0x00,
            0x41, 0x00, 0x00, 0x00, 0xbd, 0x00, 0x00, 0x00, 0xbd, 0x00, 0x00, 0x00, 0xbd, 0x00,
            0x00, 0x00, 0xbd, 0x00, 0x00, 0x00, 0xbd, 0x00, 0x00, 0x00, 0x41, 0x00, 0x00, 0x00,
            0xbd, 0x00, 0x00, 0x00, 0xbd, 0x00, 0x00, 0x00, 0x41, 0x00, 0x00, 0x00, 0x8f, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x41, 0x00, 0x00, 0x00, 0xd7, 0x00, 0x00,
        ],
        &[
            0xff, 0x06, 0x00, 0x00, b'M', b'i', b'n', b'L', b'z', 0x00, 0x03, 0x08, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
        ],
        &[
            0xff, 0x06, 0x00, 0x00, b'M', b'i', b'n', b'L', b'z', 0x01, 0x03, 0x11, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x06, 0x00, 0x00, b'M', b'i',
            b'n', b'L', b'z', 0x00, 0x01, 0xff, 0x1d, 0xc6,
        ],
        &[
            0xff, 0x06, 0x00, 0x00, b'M', b'i', b'n', b'L', b'z', 0x29, 0x03, 0x0a, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf5, 0xb8, 0x03,
            0x00, 0x00, 0x00, 0x00,
        ],
    ];
    for (i, input) in crashes.iter().enumerate() {
        // Both read paths must not panic.  Result may be Ok or Err.
        let mut out = Vec::new();
        let _ = Reader::new(*input).read_to_end(&mut out);
        let mut r = Reader::new(*input);
        while let Ok(buf) = r.fill_buf() {
            let n = buf.len();
            if n == 0 {
                break;
            }
            r.consume(n);
        }
        let _ = i; // silence in case the loop body changes
    }
}

// -------------------- cross-impl smoke --------------------

#[test]
fn decodes_go_generated_stream() {
    // 67 'a' bytes compressed by `cmd/mz c -cpu=1 -1` (Go encoder, single
    // thread, fastest level).  The trailing 0x40 chunk is Go's index chunk
    // (silently skipped by stage-C reader).
    let bytes = decode_hex(
        "ff0600004d696e4c7a0d02090000a91e7170430061ec24200100004340\
         1a000073326964780086013880808008020014 1e00000000786469 3273",
    );
    let got = decode_to_end(Reader::new(Cursor::new(&bytes))).unwrap();
    assert_eq!(got, vec![b'a'; 67]);
}

fn decode_hex(s: &str) -> Vec<u8> {
    let cleaned: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    let mut out = Vec::with_capacity(cleaned.len() / 2);
    let bytes = cleaned.as_bytes();
    for pair in bytes.chunks(2) {
        let s = std::str::from_utf8(pair).unwrap();
        out.push(u8::from_str_radix(s, 16).unwrap());
    }
    out
}

// -------------------- skip() tests --------------------

fn build_multi_block_stream(payload: &[u8], block_size: usize) -> Vec<u8> {
    use std::io::Write as _;
    let mut compressed: Vec<u8> = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(block_size)
        .build(&mut compressed)
        .unwrap();
    w.write_all(payload).unwrap();
    let _ = w.finish().unwrap();
    compressed
}

#[test]
fn skip_zero_is_noop() {
    let payload = b"hello, MinLZ".to_vec();
    let stream = build_multi_block_stream(&payload, crate::stream::MIN_BLOCK_SIZE);
    let mut reader = Reader::new(Cursor::new(stream));
    reader.skip(0).unwrap();
    let mut out = Vec::new();
    reader.read_to_end(&mut out).unwrap();
    assert_eq!(out, payload);
}

#[test]
fn skip_within_first_block_no_io() {
    // After buffering the first block via fill_buf, skip(k) where k < block
    // should not advance the underlying reader past the first chunk body.
    let payload: Vec<u8> = (0u8..255).cycle().take(8 * 1024).collect();
    let stream = build_multi_block_stream(&payload, crate::stream::MIN_BLOCK_SIZE);
    let mut reader = Reader::new(Cursor::new(stream));
    // Prime the buffer.
    let mut throwaway = [0u8; 1];
    reader.read_exact(&mut throwaway).unwrap();
    reader.skip(100).unwrap();
    let mut tail = Vec::new();
    reader.read_to_end(&mut tail).unwrap();
    assert_eq!(tail, payload[101..]);
}

#[test]
fn skip_across_block_boundary() {
    // Build payload of 3 blocks at 4 KiB.
    let payload: Vec<u8> = (0..12 * 1024).map(|i| (i as u8).wrapping_mul(17)).collect();
    let stream = build_multi_block_stream(&payload, 4 << 10);
    let mut reader = Reader::new(Cursor::new(stream));
    reader.skip(5_000).unwrap();
    let mut tail = Vec::new();
    reader.read_to_end(&mut tail).unwrap();
    assert_eq!(tail, payload[5_000..]);
}

#[test]
fn skip_entire_block_then_partial() {
    // 4 blocks, skip 2 full blocks + half of the third.
    let block_size = 4 << 10;
    let payload: Vec<u8> = (0..4 * block_size)
        .map(|i| (i as u8).wrapping_add(7))
        .collect();
    let stream = build_multi_block_stream(&payload, block_size);
    let mut reader = Reader::new(Cursor::new(stream));
    // Skip beyond first 2 blocks + 1 KiB into the third.
    reader.skip((2 * block_size + 1024) as u64).unwrap();
    let mut tail = Vec::new();
    reader.read_to_end(&mut tail).unwrap();
    assert_eq!(tail, payload[2 * block_size + 1024..]);
}

#[test]
fn skip_past_eof_errors() {
    let payload = vec![b'x'; 1024];
    let stream = build_multi_block_stream(&payload, crate::stream::MIN_BLOCK_SIZE);
    let mut reader = Reader::new(Cursor::new(stream));
    let err = reader.skip(payload.len() as u64 + 1).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    // Subsequent reads continue to surface the sticky error.
    let mut buf = [0u8; 1];
    let err2 = reader.read(&mut buf).unwrap_err();
    assert_eq!(err2.kind(), io::ErrorKind::UnexpectedEof);
}

#[test]
fn skip_across_concatenated_streams() {
    let payload: Vec<u8> = (0..10_000u32).map(|i| (i * 7) as u8).collect();
    let one = build_multi_block_stream(&payload, 4 << 10);
    let both = [one.clone(), one].concat();
    let want = [&payload[..], &payload[..]].concat();
    for n in [9_999, 10_000, 10_001, 15_000, 20_000] {
        let mut reader = Reader::new(Cursor::new(&both));
        reader.skip(n as u64).unwrap();
        let mut tail = Vec::new();
        reader.read_to_end(&mut tail).unwrap();
        assert_eq!(tail, want[n..], "skip({n})");
    }
    let err = Reader::new(Cursor::new(&both)).skip(20_001).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
}

#[test]
fn skip_then_read_matches_full_decode() {
    // Differential: full decode vs (skip k + read).
    let block_size = 4 << 10;
    let payload: Vec<u8> = (0..5 * block_size)
        .map(|i| ((i * 31) ^ (i >> 3)) as u8)
        .collect();
    let stream = build_multi_block_stream(&payload, block_size);
    for &skip in &[
        0u64,
        1,
        1024,
        4096,
        4097,
        8192,
        16_000,
        payload.len() as u64 - 1,
    ] {
        let mut reader = Reader::new(Cursor::new(&stream));
        reader.skip(skip).unwrap();
        let mut tail = Vec::new();
        reader.read_to_end(&mut tail).unwrap();
        assert_eq!(tail, payload[skip as usize..], "skip={skip}");
    }
}

#[test]
fn skip_full_block_uses_fast_path() {
    // Whole-block skip must NOT decode (per Go's "CRC not checked on
    // skipped blocks" guarantee).  We verify by corrupting the CRC of
    // an early block and confirming a skip-past-it still succeeds.
    let payload = vec![b'M'; 8 * 1024];
    let mut stream = build_multi_block_stream(&payload, crate::stream::MIN_BLOCK_SIZE);

    // Find the first compressed chunk and flip a CRC byte.  The 10-byte
    // stream identifier is followed by the first data chunk's 4-byte
    // chunk header, then its CRC.
    let crc_off = make_stream_header(DEFAULT_BLOCK_SIZE, false).len() + 4;
    stream[crc_off] ^= 0xff;

    // Reading would fail with CRC error.
    {
        let mut r = Reader::new(Cursor::new(&stream));
        let mut sink = Vec::new();
        let err = r.read_to_end(&mut sink).unwrap_err();
        // Could be CRC or InvalidData wrapping Crc.
        let s = format!("{err:?}");
        assert!(
            s.to_lowercase().contains("crc") || err.kind() == io::ErrorKind::InvalidData,
            "expected CRC error, got: {s}"
        );
    }

    // But skipping past the whole first block should succeed without
    // touching CRC.
    let mut r = Reader::new(Cursor::new(&stream));
    // The first MinLZ block is sized to `block_size` = MIN_BLOCK_SIZE.
    // Skip exactly that many bytes — the fast path covers it.
    r.skip(crate::stream::MIN_BLOCK_SIZE as u64).unwrap();
    // current_offset must reflect the skip.
    assert_eq!(r.current_offset(), crate::stream::MIN_BLOCK_SIZE as u64);
}

#[test]
fn current_offset_tracks_reads_and_skips() {
    let payload: Vec<u8> = (0..16 * 1024).map(|i| (i as u8).wrapping_mul(3)).collect();
    let stream = build_multi_block_stream(&payload, 4 << 10);
    let mut reader = Reader::new(Cursor::new(stream));
    assert_eq!(reader.current_offset(), 0);
    let mut buf = [0u8; 1000];
    reader.read_exact(&mut buf).unwrap();
    assert_eq!(reader.current_offset(), 1000);
    reader.skip(2000).unwrap();
    assert_eq!(reader.current_offset(), 3000);
    reader.read_exact(&mut buf).unwrap();
    assert_eq!(reader.current_offset(), 4000);
}

#[test]
fn comp_crc_chunk_round_trip() {
    // 0x03 = "compressed CRC" — CRC over compressed bytes after the varint.
    let payload = b"the quick brown fox the quick brown fox the quick brown fox";
    let mut chunk_body = Vec::new();
    let opts = block::EncodeOptions::new();
    let n = block::encode_chunk_body(&mut chunk_body, 0, payload, block::Level::Balanced, &opts)
        .expect("encode");
    chunk_body.truncate(n);
    // Strip the leading varint(dlen) from chunk_body to get the raw
    // compressed bytes that the CRC covers for the 0x03 chunk type.
    let (_, n) = crate::stream::format::get_uvarint(&chunk_body).unwrap();
    let crc_input = &chunk_body[n..];
    let mut s = Vec::new();
    s.extend_from_slice(&make_stream_header(DEFAULT_BLOCK_SIZE, false));
    let mut body = Vec::new();
    body.extend_from_slice(&masked_crc32c(crc_input).to_le_bytes());
    body.extend_from_slice(&chunk_body);
    push_chunk(&mut s, CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC, &body);
    push_eof(&mut s, payload.len() as u64);
    let got = decode_to_end(Reader::new(Cursor::new(&s))).unwrap();
    assert_eq!(got, payload);
}

// -------------------- ports of Go reader tests --------------------

/// Sticky errors are copies that keep only kind and message, so errors are
/// compared by message.
fn is_err(e: &io::Error, want: Error) -> bool {
    e.to_string() == want.to_string()
}

fn rand_bytes(seed: u64, n: usize) -> Vec<u8> {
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

fn write_stream(data: &[u8], b: WriterBuilder) -> Vec<u8> {
    let mut w = b.build(Vec::new()).unwrap();
    w.write_all(data).unwrap();
    w.finish().unwrap()
}

/// Offset of the `nth` (1-based) chunk whose type `pick` accepts.
fn find_chunk(b: &[u8], nth: usize, pick: impl Fn(u8) -> bool) -> usize {
    let (mut off, mut seen) = (0, 0);
    loop {
        if pick(b[off]) {
            seen += 1;
            if seen == nth {
                return off;
            }
        }
        off += CHUNK_HEADER_SIZE + read_chunk_len(&b[off + 1..]);
    }
}

/// Ports `TestReaderEmptyStream` (`minlz_test.go`): an EOF chunk directly
/// after an EOF chunk is an empty stream, so if it has a size, the size must
/// be 0 (SPEC.md 4.6), also after a `ReadSeeker` jump. The writer writes only
/// an EOF chunk for empty input, without an index, as Go (`TestIndexEmptyStream`).
#[test]
#[cfg_attr(miri, ignore = "200 KB streams too slow for miri")]
fn reader_empty_stream() {
    let data = b"Hello empty stream. ".repeat(10000);
    let a = write_stream(
        &data,
        WriterBuilder::new().block_size(64 << 10).append_index(),
    );
    let empty = write_stream(b"", WriterBuilder::new().append_index());
    assert_eq!(empty, [CHUNK_TYPE_EOF, 1, 0, 0, 0], "empty");
    let mt = MtWriterBuilder::new()
        .concurrency(2)
        .append_index()
        .build(Vec::new())
        .unwrap()
        .finish()
        .unwrap();
    assert!(mt == empty, "MtWriter: {mt:x?}");
    // Encoders always emit the EOF chunk (SPEC.md 4.6), also with nothing written or flushed.
    for flush in [false, true] {
        let mut w = WriterBuilder::new().build(Vec::new()).unwrap();
        let mut m = MtWriterBuilder::new()
            .concurrency(2)
            .build(Vec::new())
            .unwrap();
        if flush {
            w.flush().unwrap();
            m.flush().unwrap();
        }
        assert_eq!(w.finish().unwrap(), empty, "Writer, flush {flush}");
        assert_eq!(m.finish().unwrap(), empty, "MtWriter, flush {flush}");
    }
    let (_, idx) = WriterBuilder::new()
        .padding(64)
        .build(Vec::new())
        .unwrap()
        .close_index()
        .unwrap();
    assert!(idx.is_empty(), "close_index of an empty stream: {idx:x?}");
    assert!(ReadSeeker::new(Reader::new(Cursor::new(&empty))).is_err());
    let cases = [
        ("a+empty", [&a[..], &empty].concat(), Some(data.clone())),
        ("empty+a", [&empty[..], &a].concat(), Some(data.clone())),
        (
            "empty+empty",
            [&empty[..], &empty].concat(),
            Some(Vec::new()),
        ),
        (
            "a+empty+a",
            [&a[..], &empty, &a].concat(),
            Some(data.repeat(2)),
        ),
        (
            "a+nonzero-size",
            [&a[..], &[CHUNK_TYPE_EOF, 1, 0, 0, 1]].concat(),
            None,
        ),
        (
            "a+no-size",
            [&a[..], &[CHUNK_TYPE_EOF, 0, 0, 0]].concat(),
            Some(data.clone()),
        ),
    ];
    for (name, stream, want) in cases {
        let read = decode_to_end(Reader::new(Cursor::new(&stream)));
        let conc = Reader::new(Cursor::new(&stream))
            .decode_concurrent(Vec::new(), 2)
            .map(|c| c.writer);
        // Skipping past the end reads every EOF chunk.
        let skip = Reader::new(Cursor::new(&stream)).skip(u64::MAX);
        // index_stream checks EOF sizes too, so for a corrupt stream the seek takes the index of
        // `a`. It jumps into the first stream, past its identifier.
        let idx = match (crate::index::index_stream(Cursor::new(&stream)), &want) {
            (Ok(idx), Some(_)) => idx,
            (Err(e), None) if e.kind() == io::ErrorKind::InvalidData => {
                crate::index::index_stream(Cursor::new(&a)).unwrap()
            }
            (res, _) => panic!("{name}/IndexStream: {:?}", res.map(drop)),
        };
        let off = want.as_ref().map_or(data.len(), Vec::len) / 2;
        let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(&stream)), &idx).unwrap();
        rs.seek(SeekFrom::Start(off as u64)).unwrap();
        let mut seek = Vec::new();
        let seek = rs.read_to_end(&mut seek).map(|_| seek);
        let Some(want) = want else {
            for (api, res) in [
                ("Read", read.map(drop)),
                ("DecodeConcurrent", conc.map(drop)),
                ("Skip", skip),
                ("ReadSeeker", seek.map(drop)),
            ] {
                let e = res.expect_err(name);
                assert!(is_err(&e, Error::Corrupt), "{name}/{api}: {e}");
            }
            continue;
        };
        assert!(read.unwrap() == want, "{name}/Read");
        assert!(conc.unwrap() == want, "{name}/DecodeConcurrent");
        let e = skip.expect_err(name);
        assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{name}/Skip: {e}");
        assert!(seek.unwrap() == want[off..], "{name}/ReadSeeker");
    }
}

/// Ports `TestReaderSkipCRC` (`reader_test.go`), without the S2 rows: chunk
/// data kept after `skip` is CRC-checked like `read`.
#[test]
fn reader_skip_crc() {
    let random = rand_bytes(0, 16 << 10);
    let text = b"compressible text ".repeat(1 << 10);
    for data in [random, text] {
        let mut b = write_stream(
            &data,
            WriterBuilder::new().block_size(4 << 10).append_index(),
        );
        // Find the second data chunk, which holds offset 4096.
        let chunk = find_chunk(&b, 2, |t| t <= CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC);
        let typ = b[chunk];
        b[chunk + CHUNK_HEADER_SIZE] ^= 1;

        let e = Reader::new(Cursor::new(&b)).skip(4096 + 100).unwrap_err();
        assert!(is_err(&e, Error::Crc), "chunk {typ:#x}: Skip: {e}");

        let mut r = ReaderBuilder::new()
            .ignore_crc()
            .build(Cursor::new(&b))
            .unwrap();
        r.skip(4096 + 100).unwrap();
        let got = decode_to_end(&mut r).unwrap();
        assert!(
            got == data[4096 + 100..],
            "chunk {typ:#x}: Read with ignore_crc"
        );

        // Skipping to the exact end of the corrupted chunk must not leave it
        // in the buffer for a later seek back into it.
        let mut rs = ReadSeeker::new(Reader::new(Cursor::new(&b))).unwrap();
        rs.seek(SeekFrom::Start(8192)).unwrap();
        let e = rs.read_at(&mut [0; 100], 4096).unwrap_err();
        assert!(
            is_err(&e, Error::Crc),
            "chunk {typ:#x}: ReadAt after Seek: {e}"
        );
    }
}

/// Ports `TestDecodeConcurrentUncompressedCRC` (`minlz_test.go`): a bad
/// checksum of an uncompressed chunk is found at every concurrency.
#[test]
#[cfg_attr(miri, ignore = "100 KB streams too slow for miri")]
fn decode_concurrent_uncompressed_crc() {
    let data = rand_bytes(1, 100 << 10);
    let mut stream = write_stream(&data, WriterBuilder::new().block_size(16 << 10));
    let off = find_chunk(&stream, 3, |t| t == CHUNK_TYPE_UNCOMPRESSED_DATA);
    stream[off + CHUNK_HEADER_SIZE + CHECKSUM_SIZE + 10] ^= 1;
    for c in [0, 1, 2, 8] {
        let e = Reader::new(Cursor::new(&stream))
            .decode_concurrent(io::sink(), c)
            .unwrap_err();
        assert!(is_err(&e, Error::Crc), "concurrency {c}: {e}");
        let n = ReaderBuilder::new()
            .ignore_crc()
            .build(Cursor::new(&stream))
            .unwrap()
            .decode_concurrent(io::sink(), c)
            .unwrap()
            .bytes_written;
        assert_eq!(
            n,
            data.len() as u64,
            "concurrency {c}, ignoring the checksum"
        );
    }
}

/// read_uncompressed reads and checksums in pieces: a flip in any piece must fail the checksum.
#[test]
#[cfg_attr(miri, ignore = "checksums 2 MB")]
fn read_uncompressed_pieces() {
    let data = rand_bytes(2, (2 << 20) + 1000);
    let sum = masked_crc32c(&data);
    let mut buf = vec![0xa5; data.len()];
    super::read_uncompressed(&mut &data[..], &mut buf, sum, false).unwrap();
    assert!(buf == data);
    for pos in [0, 1 << 20, data.len() - 1] {
        let mut bad = data.clone();
        bad[pos] ^= 1;
        let e = super::read_uncompressed(&mut &bad[..], &mut buf, sum, false).unwrap_err();
        assert!(
            matches!(e.get_ref().and_then(|e| e.downcast_ref()), Some(Error::Crc)),
            "flip at {pos}: {e}"
        );
        super::read_uncompressed(&mut &bad[..], &mut buf, sum, true).unwrap();
    }
}

/// Port of Go's `crcTestCompressedStream`: `stream` with every 0x02 chunk
/// turned into a 0x03 chunk, and the offsets of their checksums.
fn crc_test_compressed_stream(stream: &[u8]) -> (Vec<u8>, Vec<usize>) {
    let mut converted = stream.to_vec();
    let mut checksums = Vec::new();
    let mut off = 0;
    while off < converted.len() {
        let end = off + CHUNK_HEADER_SIZE + read_chunk_len(&converted[off + 1..]);
        if converted[off] == CHUNK_TYPE_MINLZ_COMPRESSED_DATA {
            let payload = &mut converted[off + CHUNK_HEADER_SIZE..end];
            let (_, hdr_len) = get_uvarint(&payload[CHECKSUM_SIZE..]).unwrap();
            let crc = masked_crc32c(&payload[CHECKSUM_SIZE + hdr_len..]);
            payload[..CHECKSUM_SIZE].copy_from_slice(&crc.to_le_bytes());
            converted[off] = CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC;
            checksums.push(off + CHUNK_HEADER_SIZE);
        }
        off = end;
    }
    assert!(!checksums.is_empty(), "fixture has no compressed chunks");
    (converted, checksums)
}

/// Ports `TestConcurrentChunkCRC` (`reader_test.go`) at Go's `-short` size:
/// ordered decoding, CRC rejection and input-buffer reuse.
#[test]
#[cfg_attr(miri, ignore = "3 MiB stream too slow for miri")]
fn concurrent_chunk_crc() {
    const BLOCK_SIZE: usize = 256 << 10;
    const BLOCKS: usize = 12;
    let mut input = vec![0u8; BLOCKS * BLOCK_SIZE];
    for (block, b) in input.chunks_mut(BLOCK_SIZE).enumerate() {
        b.fill(block as u8);
        if block % 2 != 0 {
            for (i, v) in b[..BLOCK_SIZE / 2].iter_mut().enumerate() {
                *v = (i % 64 + block) as u8;
            }
            b[BLOCK_SIZE / 2..].copy_from_slice(&rand_bytes(82 + block as u64, BLOCK_SIZE / 2));
        }
    }
    let stream = write_stream(
        &input,
        WriterBuilder::new()
            .block_size(BLOCK_SIZE)
            .level(block::Level::Fastest),
    );
    let (comp_stream, checksums) = crc_test_compressed_stream(&stream);
    assert_eq!(checksums.len(), BLOCKS, "compressed blocks");
    for (kind, valid) in [(2, &stream), (3, &comp_stream)] {
        let got = decode_to_end(Reader::new(Cursor::new(valid))).unwrap();
        assert!(got == input, "chunk{kind:02x} sequential control");
        for concurrent in [1, 2, 4] {
            for mode in ["valid", "corrupt-first", "corrupt-last", "ignore-corrupt"] {
                let what = format!("chunk{kind:02x}/cpu{concurrent}/{mode}");
                let mut encoded = valid.clone();
                if mode != "valid" {
                    let idx = if mode == "corrupt-last" {
                        checksums.len() - 1
                    } else {
                        0
                    };
                    encoded[checksums[idx]] ^= 1;
                }
                let mut b = ReaderBuilder::new();
                if mode == "ignore-corrupt" {
                    b = b.ignore_crc();
                }
                let res = b
                    .build(Cursor::new(encoded))
                    .unwrap()
                    .decode_concurrent(Vec::new(), concurrent);
                if mode.starts_with("corrupt") {
                    let e = res.unwrap_err();
                    assert!(is_err(&e, Error::Crc), "{what}: invalid checksum: got {e}");
                    continue;
                }
                let r = res.unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(r.bytes_written, input.len() as u64, "{what}");
                assert!(r.writer == input, "{what}");
            }
        }
    }
}

/// A sink that keeps what it was given after `decode_concurrent` fails with it.
#[derive(Clone, Debug, Default)]
struct SharedSink(Arc<Mutex<Vec<u8>>>);

impl Write for SharedSink {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Ports `TestDecodeConcurrentErrorPrefix` (`reader_test.go`): `decode_concurrent` writes exactly
/// the blocks before a failed one, and reports its error even when a later chunk fails first.
#[test]
#[cfg_attr(miri, ignore = "1 MiB streams too slow for miri")]
fn decode_concurrent_error_prefix() {
    use block::Level::{Balanced, BalancedSimd};
    const BLOCK_SIZE: usize = 64 << 10;
    const BLOCKS: usize = 16;
    const BAD: usize = 2;
    let text = seek_test_data(BLOCKS * BLOCK_SIZE, 1);
    let random = rand_bytes(1, BLOCKS * BLOCK_SIZE);
    for (data, level, typ) in [
        (&random, Balanced, CHUNK_TYPE_UNCOMPRESSED_DATA),
        (&text, Balanced, CHUNK_TYPE_MINLZ_COMPRESSED_DATA),
        (&text, BalancedSimd, CHUNK_TYPE_MINLZ_SIMD),
    ] {
        let stream = write_stream(
            data,
            WriterBuilder::new().level(level).block_size(BLOCK_SIZE),
        );
        let mut chunks = Vec::new();
        let mut off = 0;
        while off < stream.len() {
            if stream[off] == typ {
                chunks.push(off);
            }
            off += CHUNK_HEADER_SIZE + read_chunk_len(&stream[off + 1..]);
        }
        assert_eq!(chunks.len(), BLOCKS, "chunk{typ:02x}");
        let mut crc_err = stream.clone();
        crc_err[chunks[BAD] + CHUNK_HEADER_SIZE] ^= 1;
        let cut = |s: &[u8], n: usize| s[..chunks[n] + CHUNK_HEADER_SIZE + 10].to_vec();
        for (name, s, want) in [
            ("checksum", crc_err.clone(), Error::Crc),
            ("truncated", cut(&stream, BAD), Error::Corrupt),
            // The dispatcher fails at the cut, usually before a worker finds the bad checksum.
            ("checksum, cut later", cut(&crc_err, BAD + 3), Error::Crc),
        ] {
            for threads in [1, 2, 4, 16] {
                let what = format!("chunk{typ:02x}/{name}/threads{threads}");
                let out = SharedSink::default();
                let e = Reader::new(Cursor::new(&s))
                    .decode_concurrent(out.clone(), threads)
                    .expect_err(&what);
                assert_eq!(e.to_string(), want.to_string(), "{what}");
                let got = out.0.lock().unwrap();
                assert!(
                    got[..] == data[..BAD * BLOCK_SIZE],
                    "{what}: wrote {} bytes, want the {} before the failed block",
                    got.len(),
                    BAD * BLOCK_SIZE
                );
            }
        }
    }
}

/// A 0x02 or 0x03 chunk body declaring a decoded length of 0 is corrupt:
/// unlike a standalone block, a chunk has no literal-only form.
#[test]
fn chunk_zero_decoded_len_is_corrupt() {
    for typ in [
        CHUNK_TYPE_MINLZ_COMPRESSED_DATA,
        CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC,
    ] {
        let payload = b"literal bytes";
        let mut body = masked_crc32c(payload).to_le_bytes().to_vec();
        body.push(0); // varint(0)
        body.extend_from_slice(payload);
        let mut s = make_stream_header(DEFAULT_BLOCK_SIZE, false).to_vec();
        push_chunk(&mut s, typ, &body);
        push_eof(&mut s, payload.len() as u64);

        let corrupt = |e: io::Error| e.kind() == io::ErrorKind::InvalidData;
        let read = decode_to_end(Reader::new(Cursor::new(&s)));
        assert!(read.is_err_and(corrupt), "{typ:#x}/Read");
        let skip = Reader::new(Cursor::new(&s)).skip(1);
        assert!(skip.is_err_and(corrupt), "{typ:#x}/Skip");
        // Skipping the whole chunk validates it too.
        let skip = Reader::new(Cursor::new(&s)).skip(100);
        assert!(skip.is_err_and(corrupt), "{typ:#x}/Skip past");
        let conc = Reader::new(Cursor::new(&s)).decode_concurrent(Vec::new(), 2);
        assert!(conc.is_err_and(corrupt), "{typ:#x}/DecodeConcurrent");
    }
}

/// An uncompressed chunk longer than any chunk of the block size is corrupt, as Go's Read and
/// DecodeConcurrent return; one that only holds more than the block size is too large.
#[test]
fn uncompressed_chunk_over_max_size() {
    let bs = crate::stream::MIN_BLOCK_SIZE;
    let max_n = block::max_encoded_len(bs).unwrap();
    for (n, corrupt) in [(bs + 1, false), (max_n, false), (max_n + 1, true)] {
        let mut s = make_stream_header(bs, false).to_vec();
        push_uncompressed_block(&mut s, &vec![0; n]);
        push_eof(&mut s, n as u64);
        let read = decode_to_end(Reader::new(Cursor::new(&s))).map(drop);
        let skip = Reader::new(Cursor::new(&s)).skip(1);
        let past = Reader::new(Cursor::new(&s)).skip(u64::MAX);
        let conc = Reader::new(Cursor::new(&s))
            .decode_concurrent(io::sink(), 2)
            .map(drop);
        for (api, res) in [
            ("Read", read),
            ("Skip", skip),
            ("Skip past", past),
            ("DecodeConcurrent", conc),
        ] {
            let e = res.expect_err(api);
            let want = if corrupt {
                Error::Corrupt
            } else {
                Error::TooLarge
            };
            assert!(is_err(&e, want), "{n}/{api}: {e}");
        }
    }
}

/// `decode_concurrent` after a `skip` over whole blocks counts them toward the
/// EOF size, as Go's `streamSize` does.
#[test]
#[cfg_attr(miri, ignore = "200 KB streams too slow for miri")]
fn skip_then_decode_concurrent() {
    let data = rand_bytes(5, 200 << 10);
    let s = write_stream(&data, WriterBuilder::new().block_size(64 << 10));
    for skip in [64 << 10, 128 << 10] {
        let mut r = Reader::new(Cursor::new(&s));
        r.skip(skip as u64).unwrap();
        let got = r.decode_concurrent(Vec::new(), 2).unwrap().writer;
        assert!(got == data[skip..], "skip {skip}");
    }
}

/// Ports `TestReaderS2AfterMinLZ` (`seek_simd_test.go`) with a MinLZ stream for the S2 one: a
/// stream with larger blocks than the one before, and smaller ones again after it.
/// `decode_concurrent` reuses buffers sized for one stream for the next.
#[test]
#[cfg_attr(miri, ignore = "1 MiB streams too slow for miri")]
fn concat_larger_blocks() {
    let (a, mut b) = (seek_test_data(200 << 10, 4), seek_test_data(600 << 10, 5));
    // Uncompressed chunks larger than the first stream allows.
    b[256 << 10..].copy_from_slice(&rand_bytes(3, 344 << 10));
    let sa = seek_test_stream(block::Level::Balanced, &a);
    let sb = write_stream(
        &b,
        WriterBuilder::new().block_size(256 << 10).append_index(),
    );
    let stream = [&sa[..], &sb, &sa].concat();
    let want = [&a[..], &b, &a].concat();
    let got = decode_to_end(Reader::new(&stream[..])).unwrap();
    assert!(got == want, "Read");
    for threads in [1, 4, 16] {
        let got = Reader::new(&stream[..]).decode_concurrent(Vec::new(), threads);
        assert!(got.unwrap().writer == want, "{threads} threads");
    }
    let skip = a.len() + (300 << 10);
    let mut r = Reader::new(&stream[..]);
    r.skip(skip as u64).unwrap();
    assert!(decode_to_end(r).unwrap() == want[skip..], "Read after Skip");
}

// -------------------- SIMD chunks (ports of minlz_test.go, seek_simd_test.go) --------------------

/// Go's `ErrCorrupt`: the stream's, or that of a block decode the stream error wraps.
fn is_corrupt(e: &io::Error) -> bool {
    is_err(e, Error::Corrupt)
        || e.to_string()
            .starts_with(&Error::Block(BlockError::Corrupt("")).to_string())
}

/// Go's `makeHeader`.
fn make_header(block_size: usize, simd: bool) -> Vec<u8> {
    make_stream_header(block_size, simd).to_vec()
}

fn eof_chunk(size: usize) -> Vec<u8> {
    let mut b = Vec::new();
    push_eof(&mut b, size as u64);
    b
}

/// A SIMD block of data.
fn simd_block(data: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    block::encode(&mut b, data, block::Level::BalancedSimd).unwrap();
    assert!(
        get_uvarint(&b[1..]).unwrap().0 >> 24 == 1,
        "not a SIMD block"
    );
    b
}

fn hello_simd() -> Vec<u8> {
    b"Hello SIMD chunk, hello SIMD stream. ".repeat(300)
}

/// Ports `TestReaderSIMDChunks`: every chunk reader takes SIMD chunks only where the format
/// allows them. Go's BlockSearcher and sidecar readers aren't in this crate.
#[test]
#[cfg_attr(
    miri,
    ignore = "SIMD encoders and 16 MiB index_stream buffers are slow under miri"
)]
fn reader_simd_chunks() {
    let data = hello_simd();
    let simd = simd_block(&data);
    let mut min_lz = Vec::new();
    block::encode(&mut min_lz, &data, block::Level::Balanced).unwrap();
    let chunk = |typ: u8, check: &[u8], block: &[u8]| {
        let mut b = Vec::new();
        push_chunk(&mut b, typ, &[check, &block[1..]].concat());
        b
    };
    let hash = crate::xxh3::hash(&data).to_le_bytes();
    let bad_hash = (crate::xxh3::hash(&data) ^ 1).to_le_bytes();
    let sum = masked_crc32c(&data).to_le_bytes();
    let eof = eof_chunk(data.len());
    let simd_chunk = chunk(CHUNK_TYPE_MINLZ_SIMD, &hash, &simd);
    let hdr = make_header(64 << 10, true);
    let no_flag = make_header(64 << 10, false);
    let bit7 = |id: &[u8]| {
        let mut id = id.to_vec();
        *id.last_mut().unwrap() |= 1 << 7;
        id
    };
    // long_id is id with the bytes ext after its stream info byte.
    let long_id = |id: &[u8], ext: &[u8]| {
        [
            &[0xff, (MAGIC_BODY_LEN + ext.len()) as u8, 0, 0][..],
            &id[4..],
            ext,
        ]
        .concat()
    };
    let short_id = [&b"\xff\x05\x00\x00"[..], MAGIC_BODY].concat();
    let min_lz_chunk = chunk(CHUNK_TYPE_MINLZ_COMPRESSED_DATA, &sum, &min_lz);
    let (_, h) = get_uvarint(&min_lz[1..]).unwrap();
    let mut too_large = vec![0];
    let mut v = [0; 10];
    let n = put_uvarint(&mut v, MAX_BLOCK_SIZE as u64 + 1);
    too_large.extend_from_slice(&v[..n]);
    too_large.extend_from_slice(&min_lz[1 + h..]);
    let max_enc = block::max_encoded_len(4 << 10).unwrap();
    let s2_id = b"\xff\x06\x00\x00S2sTwO";

    let cat = |parts: &[&[u8]]| parts.concat();
    // (name, stream, ok, the error every reader must return)
    let tests: Vec<(&str, Vec<u8>, bool, Option<Error>)> = vec![
        ("valid", cat(&[&hdr, &simd_chunk, &eof]), true, None),
        (
            "concatenated",
            cat(&[
                &no_flag,
                &chunk(CHUNK_TYPE_MINLZ_COMPRESSED_DATA, &sum, &min_lz),
                &eof,
                &hdr,
                &simd_chunk,
                &eof,
            ]),
            true,
            None,
        ),
        (
            "no-flag",
            cat(&[&no_flag, &simd_chunk, &eof]),
            false,
            Some(Error::Corrupt),
        ),
        (
            "no-flag-concatenated",
            cat(&[&hdr, &simd_chunk, &eof, &no_flag, &simd_chunk, &eof]),
            false,
            Some(Error::Corrupt),
        ),
        // This crate has no S2 fallback, so the S2 stream fails before its chunk.
        (
            "s2-concatenated",
            cat(&[&hdr, &simd_chunk, &eof, s2_id, &simd_chunk, &eof]),
            false,
            None,
        ),
        (
            "bad-hash",
            cat(&[&hdr, &chunk(CHUNK_TYPE_MINLZ_SIMD, &bad_hash, &simd), &eof]),
            false,
            Some(Error::Crc),
        ),
        (
            "truncated",
            cat(&[&hdr, &simd_chunk[..simd_chunk.len() - 10]]),
            false,
            None,
        ),
        (
            "short",
            cat(&[&hdr, b"\x10\x04\x00\x00", &hash[..4], &eof]),
            false,
            None,
        ),
        (
            "too-large",
            cat(&[&make_header(4 << 10, true), &simd_chunk, &eof]),
            false,
            Some(Error::TooLarge),
        ),
        (
            "too-large-minlz",
            cat(&[
                &make_header(MAX_BLOCK_SIZE, false),
                &chunk(CHUNK_TYPE_MINLZ_COMPRESSED_DATA, &sum, &too_large),
                &eof,
            ]),
            false,
            Some(Error::TooLarge),
        ),
        // One byte longer than the largest chunk of the block size; chunk drops the first byte.
        (
            "long-chunk",
            cat(&[
                &make_header(4 << 10, true),
                &chunk(
                    CHUNK_TYPE_MINLZ_SIMD,
                    &[],
                    &vec![0; 1 + max_enc + CHECKSUM_SIZE + 1],
                ),
                &eof,
            ]),
            false,
            Some(Error::Corrupt),
        ),
        // Flags of extension bytes that this version doesn't know are unsupported, not corrupt
        // (SPEC.md 4.1.2).
        (
            "unknown-flag",
            cat(&[&long_id(&bit7(&no_flag), &[2]), &min_lz_chunk, &eof]),
            false,
            Some(Error::Unsupported),
        ),
        (
            "unknown-flag-simd",
            cat(&[&long_id(&bit7(&hdr), &[1 << 6]), &simd_chunk, &eof]),
            false,
            Some(Error::Unsupported),
        ),
        (
            "unknown-flag-concatenated",
            cat(&[
                &hdr,
                &simd_chunk,
                &eof,
                &long_id(&bit7(&no_flag), &[2]),
                &min_lz_chunk,
                &eof,
            ]),
            false,
            Some(Error::Unsupported),
        ),
        (
            "second-extension",
            cat(&[&long_id(&bit7(&no_flag), &[1 << 7, 1]), &min_lz_chunk, &eof]),
            false,
            Some(Error::Unsupported),
        ),
        (
            "too-long-identifier",
            cat(&[
                &long_id(&no_flag, &[0; MAX_STREAM_ID_LEN - MAGIC_BODY_LEN + 1]),
                &min_lz_chunk,
                &eof,
            ]),
            false,
            Some(Error::Unsupported),
        ),
        // Extension bytes must match bit 7 and the length, and the last one must set a flag.
        (
            "bit-7",
            cat(&[&bit7(&no_flag), &min_lz_chunk, &eof]),
            false,
            Some(Error::Corrupt),
        ),
        (
            "bit-7-simd",
            cat(&[&bit7(&hdr), &simd_chunk, &eof]),
            false,
            Some(Error::Corrupt),
        ),
        (
            "extension-missing",
            cat(&[
                &long_id(&bit7(&no_flag), &[1 << 7 | 1]),
                &min_lz_chunk,
                &eof,
            ]),
            false,
            Some(Error::Corrupt),
        ),
        (
            "extension-without-flag",
            cat(&[&long_id(&bit7(&no_flag), &[0]), &min_lz_chunk, &eof]),
            false,
            Some(Error::Corrupt),
        ),
        (
            "long-identifier",
            cat(&[&long_id(&no_flag, &[0]), &min_lz_chunk, &eof]),
            false,
            Some(Error::Corrupt),
        ),
        (
            "long-identifier-concatenated",
            cat(&[
                &hdr,
                &simd_chunk,
                &eof,
                &long_id(&bit7(&hdr), &[1, 0]),
                &simd_chunk,
                &eof,
            ]),
            false,
            Some(Error::Corrupt),
        ),
        (
            "short-identifier",
            cat(&[&short_id, &min_lz_chunk, &eof]),
            false,
            Some(Error::Corrupt),
        ),
        (
            "short-identifier-concatenated",
            cat(&[&hdr, &simd_chunk, &eof, &short_id, &min_lz_chunk, &eof]),
            false,
            Some(Error::Corrupt),
        ),
    ];
    type ReadDataFn = fn(&[u8], &[u8]) -> io::Result<()>;
    // (name, whether the hash is checked, reader)
    let readers: [(&str, bool, ReadDataFn); 4] = [
        ("Read", true, |s, data| {
            let got = decode_to_end(Reader::new(s))?;
            if got != data.repeat(got.len() / data.len()) {
                return Err(io::Error::other("output mismatch"));
            }
            Ok(())
        }),
        ("DecodeConcurrent", true, |s, _| {
            Reader::new(Cursor::new(s.to_vec()))
                .decode_concurrent(io::sink(), 2)
                .map(drop)
        }),
        ("Skip", true, |s, _| {
            let mut dec = Reader::new(s);
            // Skips decode the block they end in, so every chunk is checked.
            loop {
                match dec.skip(1000) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                    Err(e) => return Err(e),
                }
            }
        }),
        ("IndexStream", false, |s, _| {
            crate::index::index_stream(s).map(drop)
        }),
    ];
    for (name, stream, ok, want) in &tests {
        for (r, hash, read) in readers {
            // index_stream returns index errors.
            let index = r == "IndexStream";
            if *name == "bad-hash" && !hash {
                continue;
            }
            let res = read(stream, &data);
            assert_eq!(res.is_ok(), *ok, "{name}/{r}: got {res:?}");
            if let (Some(want), false) = (want, index) {
                let e = res.unwrap_err();
                let matches = match want {
                    Error::Corrupt => is_corrupt(&e),
                    want => e.to_string() == want.to_string(),
                };
                assert!(matches, "{name}/{r}: got error {e}, want {want}");
            }
        }
    }
    // index_stream reports identifiers of a later version as unsupported and broken ones as
    // invalid, as Go's ErrUnsupported and ErrCorrupt.
    for (name, kind) in [
        ("unknown-flag", io::ErrorKind::Unsupported),
        ("too-long-identifier", io::ErrorKind::Unsupported),
        ("bit-7", io::ErrorKind::InvalidData),
        ("long-identifier", io::ErrorKind::InvalidData),
        ("short-identifier", io::ErrorKind::InvalidData),
    ] {
        let stream = &tests.iter().find(|t| t.0 == name).unwrap().1;
        let e = crate::index::index_stream(&stream[..]).unwrap_err();
        assert_eq!(e.kind(), kind, "{name}/IndexStream: got {e}");
    }

    // Ignoring checksums also ignores the hash.
    let bad = cat(&[&hdr, &chunk(CHUNK_TYPE_MINLZ_SIMD, &bad_hash, &simd), &eof]);
    let r = ReaderBuilder::new().ignore_crc().build(&bad[..]).unwrap();
    decode_to_end(r).expect("ignore_crc");
    let mut r = ReaderBuilder::new()
        .ignore_crc()
        .build(Cursor::new(bad.clone()))
        .unwrap();
    r.decode_concurrent(io::sink(), 2)
        .expect("ignore_crc, decode_concurrent");
    // Without a stream identifier, the flag is unknown, so SIMD chunks are taken until one is read.
    let ignore_id = |s: Vec<u8>| {
        decode_to_end(
            ReaderBuilder::new()
                .ignore_stream_id()
                .build(Cursor::new(s))
                .unwrap(),
        )
    };
    let got = ignore_id(cat(&[&simd_chunk, &eof])).expect("ignore_stream_id");
    assert!(got == data, "ignore_stream_id: output mismatch");
    let e = ignore_id(cat(&[&simd_chunk, &eof, &no_flag, &simd_chunk, &eof])).unwrap_err();
    assert!(is_corrupt(&e), "ignore_stream_id, no flag: got {e}");
    // Reset forgets the flag of the last identifier (Go's Reader.Reset).
    let mut r = ReaderBuilder::new()
        .ignore_stream_id()
        .build(Cursor::new(cat(&[&no_flag, &eof])))
        .unwrap();
    decode_to_end(&mut r).expect("ignore_stream_id, no flag, no chunks");
    r.reset(Cursor::new(cat(&[&simd_chunk, &eof])));
    let got = decode_to_end(&mut r).expect("ignore_stream_id after reset");
    assert!(got == data, "ignore_stream_id after reset: output mismatch");
}

/// Go's `blockTypeMismatches`: SIMD blocks in MinLZ chunks, a MinLZ block in a SIMD chunk and
/// reserved block types in both, all of data, as (name, bad, good). good is a valid chunk of the
/// same data; both are padded to the same length, so a stream with good can provide the index
/// of the stream with bad.
fn block_type_mismatches(data: &[u8]) -> Vec<(String, Vec<u8>, Vec<u8>)> {
    let simd = simd_block(data);
    let mut min_lz = Vec::new();
    block::encode(&mut min_lz, data, block::Level::Balanced).unwrap();
    // Streams store blocks without the indicator byte.
    let (simd, min_lz) = (&simd[1..], &min_lz[1..]);
    let chunk = |typ: u8, block: &[u8]| {
        let check = if typ == CHUNK_TYPE_MINLZ_SIMD {
            crate::xxh3::hash(data).to_le_bytes().to_vec()
        } else {
            masked_crc32c(data).to_le_bytes().to_vec()
        };
        let mut b = Vec::new();
        push_chunk(&mut b, typ, &[&check, block].concat());
        b
    };
    let good = chunk(CHUNK_TYPE_MINLZ_SIMD, simd);
    let mut m = vec![
        (
            "simd-in-0x02".to_string(),
            chunk(CHUNK_TYPE_MINLZ_COMPRESSED_DATA, simd),
            good.clone(),
        ),
        (
            "simd-in-0x03".to_string(),
            chunk(CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC, simd),
            good.clone(),
        ),
        (
            "minlz-in-0x10".to_string(),
            chunk(CHUNK_TYPE_MINLZ_SIMD, min_lz),
            chunk(CHUNK_TYPE_MINLZ_COMPRESSED_DATA, min_lz),
        ),
    ];
    let (_, h) = get_uvarint(simd).unwrap();
    for typ in [2u64, 255] {
        let mut reserved = vec![0; 10];
        let n = put_uvarint(&mut reserved, typ << 24 | data.len() as u64);
        reserved.truncate(n);
        reserved.extend_from_slice(&simd[h..]);
        for ct in [
            CHUNK_TYPE_MINLZ_COMPRESSED_DATA,
            CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC,
            CHUNK_TYPE_MINLZ_SIMD,
        ] {
            m.push((
                format!("type-{typ}-in-0x{ct:02x}"),
                chunk(ct, &reserved),
                good.clone(),
            ));
        }
    }
    let pad = |b: &[u8], n: usize| {
        let mut b = b.to_vec();
        let zeros = vec![0; n - b.len() - 4];
        push_chunk(&mut b, CHUNK_TYPE_PADDING, &zeros);
        b
    };
    for (_, bad, good) in &mut m {
        // A padding chunk has at least its 4 byte header.
        let n = bad.len().max(good.len()) + 4;
        (*bad, *good) = (pad(bad, n), pad(good, n));
    }
    m
}

type ReadFn<'a> = dyn Fn(&[u8]) -> io::Result<()> + 'a;

/// Ports `TestReaderBlockTypeMismatch`: every reader rejects a block whose type doesn't match
/// its chunk type as corrupt.
#[test]
#[cfg_attr(
    miri,
    ignore = "SIMD encoders and 16 MiB index_stream buffers are slow under miri"
)]
fn reader_block_type_mismatch() {
    let data = hello_simd();
    let eof = eof_chunk(2 * data.len());
    // Inside the second block, so ReadAt seeks to it.
    let off = data.len() as u64 + 10;
    for (name, bad_chunk, good_chunk) in block_type_mismatches(&data) {
        // The first block is valid, so the readers get past it.
        let first = [&make_header(64 << 10, true)[..], &good_chunk].concat();
        let good = [&first[..], &good_chunk, &eof].concat();
        let bad = [&first[..], &bad_chunk, &eof].concat();
        let index = crate::index::index_stream(&good[..]).unwrap();
        let readers: [(&str, &ReadFn); 5] = [
            ("Read", &|s| decode_to_end(Reader::new(s)).map(drop)),
            ("DecodeConcurrent", &|s| {
                Reader::new(Cursor::new(s.to_vec()))
                    .decode_concurrent(io::sink(), 2)
                    .map(drop)
            }),
            ("Skip", &|s| Reader::new(s).skip(off)),
            ("ReadAt", &|s| {
                let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(s)), &index)?;
                rs.read_at(&mut [0; 10], off).map(drop)
            }),
            ("IndexStream", &|s| crate::index::index_stream(s).map(drop)),
        ];
        for (r, read) in readers {
            read(&good).unwrap_or_else(|e| panic!("{name}/{r}: valid stream: {e}"));
            let e = read(&bad).expect_err(&name);
            assert!(
                r == "IndexStream" || is_corrupt(&e),
                "{name}/{r}: got error {e}, want corrupt"
            );
        }
    }
}

/// Go's `seekTestData`.
fn seek_test_data(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut b = Vec::with_capacity(n + 32);
    while b.len() < n {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        b.extend_from_slice(format!("line {}: {:x}\n", b.len(), x % (1 << 12)).as_bytes());
    }
    b.truncate(n);
    b
}

/// Go's `seekTestStream`.
fn seek_test_stream(level: block::Level, b: &[u8]) -> Vec<u8> {
    write_stream(b, WriterBuilder::new().level(level).block_size(64 << 10))
}

/// Ports `TestReadSeekerSIMDConcat` (`seek_simd_test.go`): seeks into concatenated streams with
/// and without the SIMD flag. Index jumps skip the identifier of the target stream.
#[test]
#[cfg_attr(miri, ignore = "700 KiB streams too slow for miri")]
fn read_seeker_simd_concat() {
    let (a, b) = (seek_test_data(400 << 10, 1), seek_test_data(300 << 10, 2));
    let want = [&a[..], &b].concat();
    const N: usize = 1000;
    let mut offs: Vec<usize> = (0..want.len()).step_by(16 << 10).collect();
    offs.push(a.len() - N / 2);
    offs.sort();
    for (name, lv) in [
        (
            "minlz+simd",
            [block::Level::Balanced, block::Level::BalancedSimd],
        ),
        (
            "simd+minlz",
            [block::Level::BalancedSimd, block::Level::Balanced],
        ),
    ] {
        let stream = [seek_test_stream(lv[0], &a), seek_test_stream(lv[1], &b)].concat();
        let idx = crate::index::index_stream(&stream[..]).unwrap();
        let new_rs = || ReadSeeker::with_index(Reader::new(Cursor::new(&stream)), &idx).unwrap();
        let mut got = [0u8; N];
        // Each direction on a new reader: seeks go to either stream before and after the read
        // across the boundary has read the second identifier.
        let mut rs = new_rs();
        for &off in &offs {
            let m = N.min(want.len() - off);
            rs.read_exact_at(&mut got[..m], off as u64)
                .unwrap_or_else(|e| panic!("{name}: ReadAt({off}): {e}"));
            assert!(
                got[..m] == want[off..off + m],
                "{name}: ReadAt({off}): wrong data"
            );
        }
        let mut rs = new_rs();
        for &off in offs.iter().rev() {
            let m = N.min(want.len() - off);
            rs.seek(SeekFrom::Start(off as u64)).unwrap();
            rs.read_exact(&mut got[..m])
                .unwrap_or_else(|e| panic!("{name}: Seek({off}): read: {e}"));
            assert!(
                got[..m] == want[off..off + m],
                "{name}: Seek({off}): wrong data"
            );
        }
    }
}

/// An index jump into a later concatenated stream skips its identifier: neither that stream's
/// EOF size (counted from its identifier) nor its block size may be checked against the first.
#[test]
#[cfg_attr(miri, ignore = "multi-MiB streams too slow for miri")]
fn read_seeker_concat_jump_into_later_stream() {
    let (a, b) = (seek_test_data(400 << 10, 1), seek_test_data(3 << 20, 2));
    let want = [&a[..], &b].concat();
    let sb = write_stream(
        &b,
        WriterBuilder::new()
            .level(block::Level::BalancedSimd)
            .block_size(1 << 20),
    );
    let stream = [seek_test_stream(block::Level::Balanced, &a), sb].concat();
    let idx = crate::index::index_stream(&stream[..]).unwrap();
    let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(&stream)), &idx).unwrap();
    let off = a.len() + (2 << 20) + 5;
    rs.seek(SeekFrom::Start(off as u64)).unwrap();
    let mut got = Vec::new();
    rs.read_to_end(&mut got).unwrap();
    assert!(got == want[off..]);
}

/// Ports `TestReadSeekerConcatOffsets` (`seek_simd_test.go`) without the Snappy row: offsets
/// count from the first stream, and an index jump into a later stream accepts its larger blocks,
/// uncompressed ones too, and checks its EOF chunk. Go's `WriteTo` rows have no Rust counterpart.
#[test]
#[cfg_attr(miri, ignore = "1.3 MiB streams too slow for miri")]
fn read_seeker_concat_offsets() {
    let (a, mut b) = (seek_test_data(300 << 10, 1), seek_test_data(1000 << 10, 2));
    // An uncompressed chunk larger than the first stream allows.
    b[768 << 10..].copy_from_slice(&rand_bytes(3, 232 << 10));
    let want = [&a[..], &b].concat();
    let large = write_stream(&b, WriterBuilder::new().block_size(256 << 10));
    for (name, sb) in [
        ("equal", seek_test_stream(block::Level::BalancedSimd, &b)),
        ("larger", large),
    ] {
        let stream = [seek_test_stream(block::Level::Balanced, &a), sb].concat();
        let idx = crate::index::index_stream(&stream[..]).unwrap();
        let new_rs = || ReadSeeker::with_index(Reader::new(Cursor::new(&stream)), &idx).unwrap();
        let mut rs = new_rs();
        let mut got = [0u8; 1000];
        let off = a.len() - 500;
        rs.read_exact_at(&mut got, off as u64).unwrap();
        assert!(got[..] == want[off..off + 1000], "{name}: ReadAt({off})");
        let pos = rs.stream_position().unwrap();
        assert_eq!(pos, (off + 1000) as u64, "{name}: position after ReadAt");
        rs.read_exact_at(&mut got, 10).unwrap();
        assert!(got[..] == want[10..1010], "{name}: ReadAt(10) after");
        // From an index jump into the second block of the second stream, on a reader that has
        // only read the first identifier, to the EOF chunk. Then seek to the end.
        let off = a.len() + (256 << 10) + 1000;
        let mut rs = new_rs();
        rs.seek(SeekFrom::Start(off as u64)).unwrap();
        let mut rest = Vec::new();
        rs.read_to_end(&mut rest).unwrap();
        assert!(rest == want[off..], "{name}: from {off}");
        let end = rs.seek(SeekFrom::End(0)).unwrap();
        assert_eq!(end, want.len() as u64, "{name}: Seek to end");
        assert_eq!(rs.read(&mut got).unwrap(), 0, "{name}: Read at end");
    }
}

/// A source that counts its seeks (Go `countSeeks`).
struct CountSeeks<'a> {
    c: Cursor<&'a [u8]>,
    n: usize,
}

impl Read for CountSeeks<'_> {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        self.c.read(b)
    }
}

impl Seek for CountSeeks<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.n += 1;
        self.c.seek(pos)
    }
}

/// Ports `TestReadSeekerSeekBlockEnd` (`seek_simd_test.go`): a seek to the end of the decoded
/// block, or to the position after an index jump, doesn't seek the source, which is already
/// there. Back-to-back `read_at` calls would otherwise read again from the index entry before each.
#[test]
#[cfg_attr(miri, ignore = "1 MiB stream too slow for miri")]
fn read_seeker_seek_block_end() {
    const BS: usize = 64 << 10;
    let data = seek_test_data(1 << 20, 2);
    let stream = seek_test_stream(block::Level::Balanced, &data);
    let idx = crate::index::index_stream(&stream[..]).unwrap();
    let src = CountSeeks {
        c: Cursor::new(&stream),
        n: 0,
    };
    let mut rs = ReadSeeker::with_index(Reader::new(src), &idx).unwrap();
    let mut got = vec![0; BS];
    for off in (0..data.len()).step_by(BS) {
        if off == BS {
            // The first read_at seeks to its index entry.
            rs.get_mut().n = 0;
        }
        rs.read_exact_at(&mut got, off as u64).unwrap();
        assert!(got == data[off..off + BS], "read_at({off})");
    }
    assert_eq!(rs.get_ref().n, 0, "read_at at block ends sought the source");

    let u = rs.index().find(data.len() as u64 / 2).uncompressed as usize;
    rs.seek(SeekFrom::Start(u as u64)).unwrap();
    rs.get_mut().n = 0;
    rs.read_exact_at(&mut got, u as u64).unwrap();
    assert!(got == data[u..u + BS], "read_at({u}) after seek({u})");
    assert_eq!(rs.get_ref().n, 0, "read_at({u}) after seek({u}) sought");
}

/// Ports `TestReaderReadWholeBlocks`: `read` decodes a block straight into `p` when `p` holds all
/// of it, for compressed, SIMD and uncompressed chunks, mixed with reads that don't hold a block,
/// and seeks back into such a block still find its bytes.
#[test]
#[cfg_attr(miri, ignore = "200 KB streams too slow for miri")]
fn reader_read_whole_blocks() {
    const BS: usize = 16 << 10;
    const BLOCKS: usize = 12;
    let mut input: Vec<u8> = (0..BLOCKS * BS + 1000)
        .map(|i| (i / 97 % 13) as u8)
        .collect();
    // Every third block is random, so it is stored as an uncompressed chunk.
    for b in (0..BLOCKS).step_by(3) {
        input[b * BS..(b + 1) * BS].copy_from_slice(&rand_bytes(b as u64, BS));
    }
    use block::Level::{Balanced, BalancedSimd, Fastest, SuperFastSimd};
    for level in [Fastest, Balanced, SuperFastSimd, BalancedSimd] {
        let b = WriterBuilder::new().level(level).block_size(BS);
        let stream = write_stream(&input, b.append_index());
        for (name, sizes, want) in [
            ("block", &[BS][..], BLOCKS),
            ("larger", &[3 * BS], BLOCKS),
            ("smaller", &[BS - 1], 0),
            ("mixed", &[BS, 100, 3 * BS, BS - 1, 7, BS + 1], 4),
        ] {
            let mut r = Reader::new(&stream[..]);
            let (mut got, mut direct) = (Vec::new(), 0);
            for i in 0.. {
                let mut p = vec![0; sizes[i % sizes.len()]];
                let pending = r.decoded_pos < r.decoded.len();
                let n = r.read(&mut p).unwrap();
                got.extend_from_slice(&p[..n]);
                if n == BS && !pending && r.decoded.is_empty() {
                    direct += 1;
                }
                if n == 0 {
                    break;
                }
            }
            assert!(got == input, "{level:?}/{name}: {} bytes", got.len());
            assert!(direct >= want, "{level:?}/{name}: {direct} reads into p");
        }
        let mut rs = ReadSeeker::new(Reader::new(Cursor::new(&stream))).unwrap();
        let (mut p, mut tmp) = (vec![0; 2 * BS], [0; 20]);
        for b in 0..BLOCKS {
            let n = rs.read(&mut p).unwrap();
            assert!(
                n == BS && p[..n] == input[b * BS..(b + 1) * BS],
                "{level:?}: block {b}"
            );
            assert!(
                rs.reader.decoded.is_empty(),
                "{level:?}: block {b} not read into p"
            );
            // Seek back into the block that went into p and read up to its end.
            let pos = rs.seek(SeekFrom::Current(-20)).unwrap() as usize;
            assert_eq!(pos, (b + 1) * BS - 20, "{level:?}: block {b}");
            rs.read_exact(&mut tmp).unwrap();
            assert!(
                tmp == input[pos..pos + 20],
                "{level:?}: block {b}: read after seek"
            );
        }
    }
}

/// Ports `TestReaderDecodeConcurrentAfterRead`: `decode_concurrent` carries on after `read` has
/// returned every byte of the blocks it decoded, whether they went into `p` or into the reader's
/// buffer, and fails while that holds unread bytes.
#[test]
#[cfg_attr(miri, ignore = "80 KB stream too slow for miri")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn decode_concurrent_after_read() {
    const BS: usize = 16 << 10;
    let input: Vec<u8> = (0..5 * BS).map(|i| (i / 97 % 13) as u8).collect();
    let stream = write_stream(&input, WriterBuilder::new().block_size(BS));
    for (name, sizes, fails) in [
        ("none", &[][..], false),
        ("into p", &[BS], false),
        ("buffered to block end", &[BS / 2, BS / 2], false),
        (
            "into p then buffered to block end",
            &[2 * BS, BS - 1, 1],
            false,
        ),
        ("unread buffered bytes", &[BS - 1], true),
    ] {
        let mut r = Reader::new(&stream[..]);
        let mut got = Vec::new();
        for &size in sizes {
            let mut p = vec![0; size];
            let n = r.read(&mut p).unwrap();
            assert_eq!(n, size.min(BS), "{name}");
            got.extend_from_slice(&p[..n]);
        }
        let res = r.decode_concurrent(&mut got, 2);
        assert_eq!(res.is_err(), fails, "{name}");
        assert!(fails || got == input, "{name}: {} bytes", got.len());
    }
}

/// Ports `TestReadSeekerJumpDropsBlock` (`seek_simd_test.go`, Go ede3d8e, minio/minlz#114): an
/// index jump drops the decoded block, so a read just before the jump target isn't served from it.
#[test]
#[cfg_attr(miri, ignore = "3 MiB stream too slow for miri")]
fn read_seeker_jump_drops_block() {
    let data = seek_test_data(3 << 20, 1);
    let stream = seek_test_stream(block::Level::Balanced, &data);
    let idx = crate::index::index_stream(&stream[..]).unwrap();
    let mut got = [0; 100];
    // Decode a block before the jump target, or after it. Seeking exactly to an entry doesn't
    // decode.
    for first in [0, data.len() - 1000] {
        let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(&stream)), &idx).unwrap();
        let u = rs.index().find(data.len() as u64 / 2).uncompressed as usize;
        rs.read_exact_at(&mut got, first as u64).unwrap();
        rs.seek(SeekFrom::Start(u as u64)).unwrap();
        let off = u - got.len();
        rs.read_exact_at(&mut got, off as u64).unwrap();
        assert!(
            got == data[off..off + got.len()],
            "read_at({off}) after reading at {first} and seek({u})"
        );
    }
}

/// Ports `TestDecodeConcurrentAfterWholeBlock` (Go e94cac2, minio/minlz#137): after `read` has
/// returned all of a block from the reader's buffer and `decode_concurrent` or `append_to` the
/// rest, the reader is at the end of the output.
#[test]
#[cfg_attr(miri, ignore = "256 KiB stream too slow for miri")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn decode_concurrent_after_whole_block() {
    const BS: usize = 64 << 10;
    let data = seek_test_data(4 * BS, 1);
    let stream = write_stream(&data, WriterBuilder::new().block_size(BS).append_index());
    for op in ["decode_concurrent", "append_to"] {
        let mut rs = ReadSeeker::new(Reader::new(Cursor::new(&stream))).unwrap();
        // One byte first, so the block goes through the reader's buffer.
        let mut p = vec![0; BS];
        rs.read_exact(&mut p[..1]).unwrap();
        rs.read_exact(&mut p[1..]).unwrap();
        let n = match op {
            "decode_concurrent" => {
                let d = rs.reader.decode_concurrent(io::sink(), 2).unwrap();
                d.bytes_written as usize
            }
            _ => {
                let mut b = Vec::new();
                rs.reader.append_to(&mut b, None, 2).unwrap();
                b.len()
            }
        };
        assert_eq!(n, data.len() - BS, "{op}");
        let pos = rs.stream_position().unwrap();
        assert_eq!(pos, data.len() as u64, "{op}: position");
    }
}

/// Two concatenated 400 and 300 KiB streams, their decoded bytes and index.
fn seek_test_concat() -> (Vec<u8>, Vec<u8>, usize, Vec<u8>) {
    let (a, b) = (seek_test_data(400 << 10, 1), seek_test_data(300 << 10, 2));
    let stream = [
        seek_test_stream(block::Level::Balanced, &a),
        seek_test_stream(block::Level::Balanced, &b),
    ]
    .concat();
    let idx = crate::index::index_stream(&stream[..]).unwrap();
    (stream, [&a[..], &b].concat(), a.len(), idx)
}

/// Seek offsets count from the start of the first stream, not of the stream being read: the
/// in-buffer fast path and `SeekFrom::Current` must not mix up the two streams.
#[test]
#[cfg_attr(miri, ignore = "700 KiB streams too slow for miri")]
fn read_seeker_concat_offsets_are_global() {
    let (stream, want, a_len, idx) = seek_test_concat();
    let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(&stream)), &idx).unwrap();
    let mut got = [0u8; 1000];
    let cross = a_len - 500;
    rs.read_exact_at(&mut got, cross as u64).unwrap();
    assert!(got[..] == want[cross..cross + 1000], "ReadAt({cross})");
    rs.read_exact_at(&mut got, 10).unwrap();
    assert!(got[..] == want[10..1010], "ReadAt(10) after crossing");

    rs.read_exact_at(&mut got, cross as u64).unwrap();
    let end = (cross + 1000) as u64;
    assert_eq!(rs.stream_position().unwrap(), end);
    assert_eq!(rs.seek(SeekFrom::Current(-1000)).unwrap(), cross as u64);
    rs.read_exact(&mut got).unwrap();
    assert!(
        got[..] == want[cross..cross + 1000],
        "read after Current(-1000)"
    );
    assert_eq!(rs.seek(SeekFrom::Current(100)).unwrap(), end + 100);
    rs.read_exact(&mut got).unwrap();
    assert!(
        got[..] == want[end as usize + 100..][..1000],
        "read after Current(100)"
    );
}

/// Reads through the second stream's EOF chunk, which is checked when its identifier was read
/// and only bounded after an index jump skipped it.
#[test]
#[cfg_attr(miri, ignore = "700 KiB streams too slow for miri")]
fn read_seeker_concat_reads_through_eof() {
    let (stream, want, a_len, idx) = seek_test_concat();
    let mut bad = stream.clone();
    let eof = find_chunk(&bad, 2, |t| t == CHUNK_TYPE_EOF);
    bad[eof + CHUNK_HEADER_SIZE] ^= 1;
    // A sequential crossing reads the second identifier, a jump past its first block doesn't.
    for (off, checked) in [(a_len - 500, true), (a_len + (100 << 10), false)] {
        let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(&stream)), &idx).unwrap();
        rs.seek(SeekFrom::Start(off as u64)).unwrap();
        let mut got = Vec::new();
        rs.read_to_end(&mut got).unwrap();
        assert!(got == want[off..], "Seek({off})");
        // Past the last EOF chunk a seek rereads the first identifier.
        assert_eq!(rs.read_at(&mut [0; 10], want.len() as u64).unwrap(), 0);
        let mut got = [0; 1000];
        rs.read_exact_at(&mut got, 10).unwrap();
        assert!(
            got[..] == want[10..1010],
            "Seek({off}): ReadAt(10) after EOF"
        );

        let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(&bad)), &idx).unwrap();
        rs.seek(SeekFrom::Start(off as u64)).unwrap();
        let res = rs.read_to_end(&mut Vec::new());
        if checked {
            let e = res.expect_err("bad EOF size");
            assert!(is_corrupt(&e), "Seek({off}): {e}");
        } else {
            res.unwrap();
        }
    }
    // After reading the second stream from a crossing, the fast path must find the first.
    let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(&stream)), &idx).unwrap();
    rs.read_exact_at(&mut [0; 1000], (a_len - 500) as u64)
        .unwrap();
    rs.seek(SeekFrom::Start(10)).unwrap();
    let mut got = Vec::new();
    rs.read_to_end(&mut got).unwrap();
    assert!(got == want[10..], "Seek(10) after crossing");

    let e = decode_to_end(Reader::new(Cursor::new(&bad))).unwrap_err();
    assert!(is_corrupt(&e), "Reader: {e}");
    assert!(decode_to_end(Reader::new(Cursor::new(&stream))).unwrap() == want);
    let skip = a_len + (64 << 10);
    let mut r = Reader::new(Cursor::new(&stream));
    r.skip(skip as u64).unwrap();
    assert_eq!(r.current_offset(), skip as u64);
    let got = r.decode_concurrent(Vec::new(), 2).unwrap().writer;
    assert!(got == want[skip..], "skip then decode_concurrent");
}

/// After an index jump the EOF size still bounds the stream: a chunk cut from the jumped-into
/// stream fails as it does for a sequential read, and the exact check resumes at the next
/// stream identifier.
#[test]
#[cfg_attr(miri, ignore = "640 KiB streams too slow for miri")]
fn read_seeker_jump_detects_dropped_chunk() {
    let data = seek_test_data(640 << 10, 7);
    let stream = seek_test_stream(block::Level::Balanced, &data);
    let idx = crate::index::index_stream(&stream[..]).unwrap();
    let off = find_chunk(&stream, 8, |t| {
        t == CHUNK_TYPE_MINLZ_COMPRESSED_DATA || t == CHUNK_TYPE_UNCOMPRESSED_DATA
    });
    let len = CHUNK_HEADER_SIZE + read_chunk_len(&stream[off + 1..]);
    let cut = [&stream[..off], &stream[off + len..]].concat();
    let cases = [
        [&cut[..], &stream].concat(),
        [&stream[..], &cut].concat(),
        cut,
    ];
    for (i, s) in cases.iter().enumerate() {
        let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(s)), &idx).unwrap();
        rs.seek(SeekFrom::Start((2 << 16) + 5)).unwrap();
        let e = rs.read_to_end(&mut Vec::new()).unwrap_err();
        assert!(is_corrupt(&e), "case {i}: {e}");
    }
}

/// After an index jump the stream starts at or before the target, so its EOF size is at least
/// what follows the target: extra data longer than the distance from the stream start to the
/// target fails as it does for a sequential read.
#[test]
#[cfg_attr(miri, ignore = "768 KiB streams too slow for miri")]
fn read_seeker_jump_detects_extra_data() {
    let data = seek_test_data(640 << 10, 7);
    let stream = seek_test_stream(block::Level::Balanced, &data);
    let idx = crate::index::index_stream(&stream[..]).unwrap();
    let off = find_chunk(&stream, 4, |t| {
        t == CHUNK_TYPE_MINLZ_COMPRESSED_DATA || t == CHUNK_TYPE_UNCOMPRESSED_DATA
    });
    let chunk = &stream[off..off + CHUNK_HEADER_SIZE + read_chunk_len(&stream[off + 1..])];
    // Two copies of a 64 KiB block after the jump target at 64 KiB.
    let dup = [&stream[..off], chunk, chunk, &stream[off..]].concat();
    let e = decode_to_end(Reader::new(&dup[..])).unwrap_err();
    assert!(is_corrupt(&e), "Reader: {e}");
    let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(&dup)), &idx).unwrap();
    rs.seek(SeekFrom::Start((1 << 16) + 5)).unwrap();
    let e = rs.read_to_end(&mut Vec::new()).unwrap_err();
    assert!(is_corrupt(&e), "ReadSeeker: {e}");
}

/// What an index jump leaves unknown about the stream start ends at the next stream identifier,
/// not only at an EOF chunk: the next stream's EOF size is checked exactly even when the
/// jumped-into stream has no EOF chunk.
#[test]
#[cfg_attr(miri, ignore = "700 KiB streams too slow for miri")]
fn read_seeker_jump_ends_at_next_identifier() {
    let (stream, want, _, _) = seek_test_concat();
    let eof = |nth| find_chunk(&stream, nth, |t| t == CHUNK_TYPE_EOF);
    let (ea, eb) = (eof(1), eof(2));
    let ea_end = ea + CHUNK_HEADER_SIZE + read_chunk_len(&stream[ea + 1..]);
    // The second stream's EOF size includes the first stream, which after a jump into the first
    // only the second identifier rules out.
    let bad = [&stream[..ea], &stream[ea_end..eb], &eof_chunk(want.len())].concat();
    // index_stream rejects a stream without its EOF chunk, so the jump uses the index of the
    // first stream, which ends there.
    let e = crate::index::index_stream(&bad[..]).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::InvalidData, "IndexStream: {e}");
    let idx = crate::index::index_stream(&bad[..ea]).unwrap();
    let e = decode_to_end(Reader::new(&bad[..])).unwrap_err();
    assert!(is_corrupt(&e), "Reader: {e}");
    let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(&bad)), &idx).unwrap();
    rs.seek(SeekFrom::Start((1 << 16) + 5)).unwrap();
    let e = rs.read_to_end(&mut Vec::new()).unwrap_err();
    assert!(is_corrupt(&e), "ReadSeeker: {e}");
}

/// Ports `TestReaderSIMDFlagStrict` (`seek_simd_test.go`): reads still require the flag of the
/// last identifier they read.
#[test]
#[cfg_attr(miri, ignore = "200 KiB streams too slow for miri")]
fn reader_simd_flag_strict() {
    let a = seek_test_data(200 << 10, 1);
    let simd = seek_test_stream(block::Level::BalancedSimd, &a);
    let mut no_flag = simd.clone();
    no_flag[CHUNK_HEADER_SIZE + MAGIC_BODY_LEN - 1] &= !STREAM_FLAG_SIMD;
    let e = decode_to_end(Reader::new(&no_flag[..])).unwrap_err();
    assert!(is_corrupt(&e), "sequential read: got {e}");

    // index_stream rejects no_flag, so index the stream with the flag; the offsets are the same.
    let idx = crate::index::index_stream(&[&simd[..], &simd].concat()[..]).unwrap();
    let stream = [&simd[..], &no_flag].concat();
    let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(&stream)), &idx).unwrap();
    let e = rs
        .read_at(&mut [0; 1000], a.len() as u64 - 500)
        .unwrap_err();
    assert!(
        is_corrupt(&e),
        "read on into a stream without the flag: got {e}"
    );
}

// -------------------- seeded ports of Go's stream fuzzers --------------------

fn xorshift(seed: u64) -> impl FnMut() -> u64 {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }
}

/// Inputs for the stream fuzzers: text, random bytes, runs and a mix, of sizes around the
/// block sizes.
fn fuzz_inputs() -> Vec<Vec<u8>> {
    let mut rng = xorshift(0xf022);
    let mut out = vec![Vec::new(), b"x".to_vec()];
    for n in [100, 5000, 20 << 10, 70 << 10] {
        let text = seek_test_data(n, n as u64);
        let random: Vec<u8> = (0..n).map(|_| rng() as u8).collect();
        let runs: Vec<u8> = (0..n).map(|i| (i / 300 % 7) as u8).collect();
        let mix = [&text[..n / 2], &random[n / 2..]].concat();
        out.extend([text, random, runs, mix]);
    }
    out
}

/// Applies 1 to 4 random edits: bit flips, byte overwrites, cuts and short appends.
fn mutate(rng: &mut impl FnMut() -> u64, b: &[u8]) -> Vec<u8> {
    let mut d = b.to_vec();
    for _ in 0..1 + rng() % 4 {
        if d.is_empty() {
            d.push(rng() as u8);
            continue;
        }
        let i = rng() as usize % d.len();
        match rng() % 4 {
            0 => d[i] ^= 1 << (rng() % 8),
            1 => d[i] = rng() as u8,
            2 => d.truncate(i),
            _ => d.extend((0..1 + rng() % 8).map(|_| rng() as u8)),
        }
    }
    d
}

/// Go's `FuzzStreamEncode` over [`fuzz_inputs`]: the encoders vary the stream options, with
/// four write methods, and Read or decode_concurrent.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn fuzz_stream_encode_seeded() {
    // (level, block size, concurrency, padding)
    let encoders = [
        (block::Level::SuperFast, 128 << 10, 1, 0),
        (block::Level::FastestSimd, 4 << 10, 1, 0),
        (block::Level::BalancedSimdDelta, 16 << 10, 2, 1 << 10),
        (block::Level::SuperFastSimd, 64 << 10, 2, 0),
    ];
    for data in fuzz_inputs() {
        for (i, &(level, bs, conc, padding)) in encoders.iter().enumerate() {
            let k = data.len() / 3;
            let write_method = (data.len() + i) % 4;
            let comp = if conc == 1 {
                let mut w = WriterBuilder::new()
                    .level(level)
                    .block_size(bs)
                    .padding(padding)
                    .append_index()
                    .build(Vec::new())
                    .unwrap();
                match write_method {
                    0 => w.write_all(&data).unwrap(),
                    1 => {
                        for c in data.chunks(1000) {
                            w.write_all(c).unwrap();
                        }
                    }
                    2 => drop(io::copy(&mut &data[..], &mut w).unwrap()),
                    _ => {
                        // Buffered data, then a flush: short blocks.
                        w.write_all(&data[..k]).unwrap();
                        w.flush().unwrap();
                        w.write_all(&data[k..2 * k]).unwrap();
                        w.flush().unwrap();
                        w.write_all(&data[2 * k..]).unwrap();
                    }
                }
                // The writer counts blocks as it emits them.
                w.flush().unwrap();
                assert_eq!(w.written().uncompressed, data.len() as u64, "encoder {i}");
                w.finish().unwrap()
            } else {
                let mut w = MtWriterBuilder::new()
                    .level(level)
                    .block_size(bs)
                    .padding(padding)
                    .concurrency(conc)
                    .append_index()
                    .build(Vec::new())
                    .unwrap();
                match write_method {
                    0 => w.write_all(&data).unwrap(),
                    1 => {
                        for c in data.chunks(1000) {
                            w.write_all(c).unwrap();
                        }
                    }
                    2 => drop(io::copy(&mut &data[..], &mut w).unwrap()),
                    _ => {
                        // EncodeBuffer after buffered data, and a Flush: short blocks.
                        w.write_all(&data[..k]).unwrap();
                        w.encode_buffer(&data[k..2 * k]).unwrap();
                        w.flush().unwrap();
                        w.write_all(&data[2 * k..]).unwrap();
                    }
                }
                w.flush().unwrap();
                assert_eq!(w.written().uncompressed, data.len() as u64, "encoder {i}");
                w.finish().unwrap()
            };
            if padding > 1 {
                assert_eq!(comp.len() % padding as usize, 0, "encoder {i}");
            }
            let got = if (i + comp.len()) % 2 == 0 {
                decode_to_end(Reader::new(&comp[..]))
            } else {
                Reader::new(Cursor::new(comp))
                    .decode_concurrent(Vec::new(), 2)
                    .map(|c| c.writer)
            };
            let got = got.unwrap_or_else(|e| panic!("encoder {i}, write {write_method}: {e}"));
            assert!(got == data, "encoder {i}, write {write_method}: mismatch");
        }
    }
}

/// Go's `FuzzStreamDecode` over streams of [`fuzz_inputs`] (block size 8 KiB: Balanced,
/// BalancedSimd with an index, uncompressed with an index) and seeded mutations of them: Read
/// and decode_concurrent agree, and on valid streams Skip matches Read.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn fuzz_stream_decode_seeded() {
    let mut seeds = Vec::new();
    for data in fuzz_inputs() {
        for b in [
            WriterBuilder::new().block_size(8 << 10),
            WriterBuilder::new()
                .block_size(8 << 10)
                .level(block::Level::BalancedSimd)
                .append_index(),
            WriterBuilder::new()
                .block_size(8 << 10)
                .uncompressed()
                .append_index(),
        ] {
            seeds.push(write_stream(&data, b));
        }
    }
    let new_reader = |data: &[u8]| {
        ReaderBuilder::new()
            .ignore_crc()
            .max_block_size(1 << 20)
            .build(Cursor::new(data.to_vec()))
            .unwrap()
    };
    let mut rng = xorshift(0x5eed);
    for seed in &seeds {
        for m in 0..20 {
            let data = if m == 0 {
                seed.clone()
            } else {
                mutate(&mut rng, seed)
            };
            let read = decode_to_end(new_reader(&data));
            let conc = new_reader(&data)
                .decode_concurrent(Vec::new(), 2)
                .map(|c| c.writer);
            assert_eq!(read.is_ok(), conc.is_ok(), "{read:?} vs {conc:?}");
            let Ok(read) = read else { continue };
            assert!(read == conc.unwrap(), "output mismatch");

            // Skip doesn't decode skipped blocks, so it only must match Read on valid streams.
            let skip = data.len() / 2;
            let mut dec = new_reader(&data);
            let res = dec.skip(skip as u64);
            if skip > read.len() {
                assert!(res.is_err(), "skip past end");
                continue;
            }
            res.unwrap_or_else(|e| panic!("skip {skip} of {}: {e}", read.len()));
            let tail = decode_to_end(dec).unwrap();
            assert!(tail == read[skip..], "skip mismatch");
        }
    }
}
// -------------------- chunk body validation --------------------

/// A compressed chunk has no `dlen == 0` literal form (only standalone
/// blocks do), and its compressed bytes never exceed `dlen`.  Every decode
/// path must reject both, including a skip that drops the whole chunk.
#[test]
fn rejects_chunk_with_zero_or_short_dlen() {
    for (dlen, rest) in [(0u64, &b"hello world"[..]), (1, &[0xaa; 10][..])] {
        let mut varint = [0u8; 10];
        let n = put_uvarint(&mut varint, dlen);
        let mut body = masked_crc32c(rest).to_le_bytes().to_vec();
        body.extend_from_slice(&varint[..n]);
        body.extend_from_slice(rest);
        let mut s = make_stream_header(DEFAULT_BLOCK_SIZE, false).to_vec();
        push_chunk(&mut s, CHUNK_TYPE_MINLZ_COMPRESSED_DATA, &body);
        push_eof(&mut s, rest.len() as u64);

        let err = decode_to_end(Reader::new(Cursor::new(&s))).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "dlen={dlen}: read");
        let err = Reader::new(Cursor::new(&s)).skip(1).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "dlen={dlen}: skip");
        let err = Reader::new(Cursor::new(s.clone()))
            .decode_concurrent(Vec::new(), 2)
            .unwrap_err();
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "dlen={dlen}: concurrent"
        );
        assert!(
            crate::index_stream(Cursor::new(&s)).is_err(),
            "dlen={dlen}: index"
        );
    }
}

#[test]
fn reader_types_are_send() {
    fn assert_send<T: Send>() {}
    assert_send::<ReaderBuilder>();
    assert_send::<Reader<Cursor<Vec<u8>>>>();
    assert_send::<ReadSeeker<Cursor<Vec<u8>>>>();
}

#[test]
fn accessors_reach_the_source() {
    let stream = write_stream(b"accessors", WriterBuilder::new().append_index());
    let mut r = Reader::new(Cursor::new(stream.clone()));
    assert_eq!(r.get_ref().get_ref(), &stream);
    r.get_mut().set_position(0);
    assert_eq!(r.into_inner().into_inner(), stream);

    let mut rs = ReadSeeker::new(Reader::new(Cursor::new(stream.clone()))).unwrap();
    assert_eq!(rs.get_ref().get_ref(), &stream);
    rs.get_mut().set_position(0);
    assert_eq!(rs.into_inner().into_inner(), stream);
}

#[test]
fn decode_concurrent_into_borrowed_sink() {
    let data = rand_bytes(2, 40 << 10);
    let stream = write_stream(&data, WriterBuilder::new().block_size(16 << 10));
    let mut out = Vec::new();
    let n = Reader::new(Cursor::new(&stream))
        .decode_concurrent(&mut out, 2)
        .unwrap()
        .bytes_written;
    assert_eq!(n, data.len() as u64);
    assert_eq!(out, data);
}

#[test]
fn builder_rejects_bad_config() {
    let empty = || Cursor::new(Vec::<u8>::new());
    let is_config = |res: io::Result<Reader<Cursor<Vec<u8>>>>| {
        let e = res.err().expect("config error");
        e.kind() == io::ErrorKind::InvalidInput
            && matches!(
                e.get_ref().and_then(|e| e.downcast_ref()),
                Some(Error::Config(_))
            )
    };
    let cb = |_: u8, _: &[u8]| Ok(());
    for id in [0x00, 0x7f, 0xfe, 0xff] {
        let res = ReaderBuilder::new()
            .user_chunk_callback(id, cb)
            .build(empty());
        assert!(is_config(res), "id 0x{id:02x}");
    }
    for id in [0x80, 0xfd] {
        let res = ReaderBuilder::new()
            .user_chunk_callback(id, cb)
            .build(empty());
        assert!(res.is_ok(), "id 0x{id:02x}");
    }
    assert!(is_config(
        ReaderBuilder::new().max_block_size(0).build(empty())
    ));
}

#[test]
fn decode_concurrent_callback_panic_returns() {
    // The timeout below runs on Miri's virtual clock, which 100 KB blocks overrun.
    let n = if cfg!(miri) { 1_000 } else { 100_000 };
    let mut w = crate::stream::Writer::new(Vec::new());
    w.write_all(&vec![7u8; n]).unwrap();
    w.add_user_chunk(0x80, b"boom").unwrap();
    w.write_all(&vec![8u8; n]).unwrap();
    let stream = w.finish().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ReaderBuilder::new()
                .user_chunk_callback(0x80, |_, _| panic!("callback panic"))
                .build(Cursor::new(&stream))
                .unwrap()
                .decode_concurrent(Vec::new(), 2)
                .map(drop)
        }));
        let _ = tx.send(res.is_err());
    });
    let panicked = rx.recv_timeout(std::time::Duration::from_secs(10));
    assert_eq!(
        panicked,
        Ok(true),
        "decode_concurrent must unwind, not hang"
    );
}

/// Every chunk type, also with a dictionary, decodes straight into slices of the size of its
/// block, and a checksum or hash that doesn't match fails a read straight into the caller's
/// buffer as one through the reader's, and stays; `ignore_crc` reads the data.
#[test]
fn direct_read_every_chunk_type() {
    const BS: usize = 4 << 10;
    let n = if cfg!(miri) {
        2 * BS + 100
    } else {
        5 * BS + 100
    };
    let mut data: Vec<u8> = (0..n).map(|i| (i / 5 % 11) as u8).collect();
    data[BS + 7] = 0xee;
    let content: Vec<u8> = (0..2048)
        .map(|i| (i / 5 % 11) as u8 ^ (i as u8 & 1))
        .collect();
    let dict = crate::dict::Dict::from_content(&content, None).unwrap();
    let b = || WriterBuilder::new().block_size(BS);
    // Blocks with the dictionary hold the block size less its content.
    let bd = || {
        WriterBuilder::new()
            .block_size(BS + 2048)
            .dict(dict.clone())
    };
    let base = write_stream(&data, b());
    let mut streams = vec![
        ("0x02", base.clone()),
        ("0x03", crc_test_compressed_stream(&base).0),
        ("0x01", write_stream(&data, b().uncompressed())),
        ("dict 0x02", write_stream(&data, bd())),
    ];
    if !cfg!(miri) {
        let simd = block::Level::BalancedSimd;
        streams.push(("0x10", write_stream(&data, b().level(simd))));
        streams.push(("dict 0x10", write_stream(&data, bd().level(simd))));
    }
    for (name, s) in &streams {
        let mut r = Reader::new(&s[..]);
        let mut got = Vec::new();
        loop {
            let mut p = vec![0xa5; BS.min(data.len() - got.len()).max(1)].into_boxed_slice();
            let k = r.read(&mut p).unwrap();
            if k == 0 {
                break;
            }
            got.extend_from_slice(&p[..k]);
        }
        assert!(got == data, "{name}");
        let first = find_chunk(s, 1, |t| matches!(t, 0x01 | 0x02 | 0x03 | 0x10));
        let mut bad = s.clone();
        bad[first + CHUNK_HEADER_SIZE] ^= 1;
        for size in [BS, 100] {
            let mut r = Reader::new(&bad[..]);
            let mut p = vec![0xa5; size];
            let e = r.read(&mut p).expect_err(name);
            assert!(is_err(&e, Error::Crc), "{name}, read of {size}: {e}");
            assert!(
                r.read(&mut p).is_err(),
                "{name}, read of {size}: not sticky"
            );
        }
        let mut r = ReaderBuilder::new().ignore_crc().build(&bad[..]).unwrap();
        let mut got = vec![0; data.len()];
        r.read_exact(&mut got).unwrap();
        assert!(got == data, "{name}: ignore_crc");
    }
}

/// After a block fails to decode, through the reader's buffer or straight into the caller's,
/// `consume` and `fill_buf` don't panic, and the error stays.
#[test]
fn consume_after_block_error() {
    const BS: usize = 4 << 10;
    let data: Vec<u8> = (0..3 * BS).map(|i| (i / 5 % 11) as u8).collect();
    for level in [block::Level::BalancedSimd, block::Level::Balanced] {
        let mut s = write_stream(&data, WriterBuilder::new().block_size(BS).level(level));
        // The body of the second data chunk, past its checksum and header.
        let second = find_chunk(&s, 2, |t| matches!(t, 0x02 | 0x10));
        let end = second + CHUNK_HEADER_SIZE + read_chunk_len(&s[second + 1..]);
        s[end - 3] ^= 0xff;
        for size in [100, BS] {
            let mut r = Reader::new(&s[..]);
            // The first block through the reader's buffer, read to its end.
            let mut p = vec![0; BS];
            r.read_exact(&mut p[..1]).unwrap();
            r.read_exact(&mut p[1..]).unwrap();
            r.read(&mut p[..size]).expect_err("damaged block");
            r.consume(0);
            assert!(
                r.fill_buf().is_err(),
                "{level:?}, read of {size}: not sticky"
            );
            assert!(
                r.read(&mut p).is_err(),
                "{level:?}, read of {size}: not sticky"
            );
        }
    }
}

/// After a read fails at a block in the reader's buffer, `decode_concurrent` and `append_to`
/// return that error, not `InvalidInput` for the bytes of the failed block left in the buffer.
#[test]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn concurrent_after_crc_error() {
    const BS: usize = 4 << 10;
    let data: Vec<u8> = (0..3 * BS).map(|i| (i / 5 % 11) as u8).collect();
    let b = || WriterBuilder::new().block_size(BS);
    for (name, mut s) in [
        ("MinLZ", write_stream(&data, b())),
        ("uncompressed", write_stream(&data, b().uncompressed())),
    ] {
        let second = find_chunk(&s, 2, |t| matches!(t, 0x01 | 0x02));
        s[second + CHUNK_HEADER_SIZE] ^= 1;
        for api in ["decode_concurrent", "append_to"] {
            let mut r = Reader::new(&s[..]);
            let mut p = vec![0; BS];
            r.read_exact(&mut p[..1]).unwrap();
            r.read_exact(&mut p[1..]).unwrap();
            r.read(&mut p[..100]).expect_err(name);
            let e = match api {
                "decode_concurrent" => r.decode_concurrent(io::sink(), 2).map(drop),
                _ => r.append_to(&mut Vec::new(), None, 2),
            }
            .unwrap_err();
            assert!(is_err(&e, Error::Crc), "{name}, {api}: {e}");
        }
    }
}

/// A seek one byte past the end of the decoded block goes through the index, and a seek to its
/// end, after a jump back into it, reads on from the source.
#[test]
#[cfg_attr(miri, ignore = "64 KiB stream too slow for miri")]
fn read_seeker_seek_past_block_end() {
    const BS: usize = 16 << 10;
    let data = seek_test_data(4 * BS, 1);
    let stream = write_stream(&data, WriterBuilder::new().block_size(BS).append_index());
    let mut rs = ReadSeeker::new(Reader::new(Cursor::new(&stream))).unwrap();
    let mut p = vec![0; BS];
    rs.read_exact(&mut p[..1]).unwrap();
    rs.read_exact(&mut p[1..]).unwrap();
    for pos in [BS + 1, BS] {
        let mut got = [0; 100];
        rs.read_exact_at(&mut got, pos as u64).unwrap();
        assert!(got[..] == data[pos..pos + 100], "read_at({pos})");
        // Back to the end of the first block, through the index and the reader's buffer.
        rs.seek(SeekFrom::Start(BS as u64 - 1)).unwrap();
        rs.read_exact(&mut got[..1]).unwrap();
    }
}

/// After an index jump, output read through the reader's buffer counts toward the output since
/// the jump: the next stream identifier without the EOF chunk of the stream jumped into is
/// corrupt.
#[test]
#[cfg_attr(miri, ignore = "48 KiB streams too slow for miri")]
fn read_seeker_jump_buffered_block_then_identifier() {
    const BS: usize = 16 << 10;
    let (a, b) = (seek_test_data(2 * BS, 1), seek_test_data(BS, 2));
    let sa = write_stream(&a, WriterBuilder::new().block_size(BS));
    let sb = write_stream(&b, WriterBuilder::new().block_size(BS));
    let idx = crate::index::index_stream(&[&sa[..], &sb].concat()[..]).unwrap();
    let eof = find_chunk(&sa, 1, |t| t == CHUNK_TYPE_EOF);
    let cut = [&sa[..eof], &sb].concat();
    let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(&cut)), &idx).unwrap();
    // A jump to the second block of the first stream, read through the reader's buffer.
    rs.seek(SeekFrom::Start(BS as u64)).unwrap();
    let mut got = vec![0; BS];
    rs.read_exact(&mut got[..1]).unwrap();
    rs.read_exact(&mut got[1..]).unwrap();
    assert!(got == a[BS..]);
    let e = rs.read(&mut got).unwrap_err();
    assert!(is_corrupt(&e), "{e}");
}

/// The decode buffer zero-fills only where it grows: an output overwrites the bytes of earlier
/// ones, also after a smaller classic block, a dropped output, a reset, and with a content.
#[test]
fn dec_buf_overwrites() {
    use super::{DecBuf, decode_minlz_block};
    let src = b"bytes of an earlier block, which a later one overwrites; ".repeat(20);
    let half = &src[..src.len() / 2];
    let mut body = Vec::new();
    let opts = block::EncodeOptions::new();
    let n = block::encode_chunk_body(&mut body, 0, half, block::Level::Balanced, &opts).unwrap();
    let check = |b: &mut DecBuf, what: &str| {
        b.room(src.len(), None, 1 << 20);
        assert!(b.out_mut(src.len()) == src, "{what}: zero-filled");
    };
    let mut b = DecBuf::default();
    b.room(src.len(), None, 1 << 20);
    b.out_mut(src.len()).copy_from_slice(&src);
    b.room(half.len(), None, 1 << 20);
    decode_minlz_block(&mut b, &body[..n], half.len(), 0, 0, None).unwrap();
    assert!(*b == *half);
    check(&mut b, "classic");
    b.clear();
    check(&mut b, "clear");
    b.reset();
    check(&mut b, "reset");
    let d = crate::Dict::from_content(&src[..100], None).unwrap();
    b.room(src.len() - 100, Some(&d), 1 << 20);
    assert!(
        b.with_content_mut(src.len() - 100) == src,
        "content: zero-filled"
    );
}
