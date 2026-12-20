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

//! Indexes that list streams (chunk 0x41, `SPEC_DICT.md` 3.4), `index_stream` on streams with
//! dictionary chunks, and `load_stream` joining the indexes of concatenated streams
//! (`SPEC.md` 4.12.1).

use std::io::{Cursor, Write};

use super::*;
use crate::stream::{ReadSeeker, Reader, WriterBuilder};

/// A listed stream as a test stores it, unchecked: position, identifier, and the dictionary ID
/// and chunk size of a stream with the dictionary flag.
#[derive(Clone)]
struct Raw {
    pos: i64,
    id: Vec<u8>,
    dict: Option<(u64, i64)>,
}

fn raw(pos: i64, id: &[u8], dict: Option<(u64, i64)>) -> Raw {
    Raw {
        pos,
        id: id.to_vec(),
        dict,
    }
}

fn varints(vals: &[i64]) -> Vec<u8> {
    let mut b = Vec::new();
    for &v in vals {
        put_varint(&mut b, v);
    }
    b
}

/// The streams `ss` as a 0x41 index stores them.
fn stream_list(ss: &[Raw]) -> Vec<u8> {
    let mut b = varints(&[ss.len() as i64]);
    for s in ss {
        put_varint(&mut b, s.pos);
        b.extend_from_slice(&s.id);
        if let Some((id, size)) = s.dict {
            b.extend_from_slice(&id.to_le_bytes());
            put_varint(&mut b, size);
        }
    }
    b
}

fn set_chunk_len(b: &mut [u8]) {
    let n = b.len() - 4;
    b[1..4].copy_from_slice(&(n as u32).to_le_bytes()[..3]);
}

/// The 0x41 chunk `chunk` without streams, with `list` in place of its empty stream list, which
/// ends the chunk there (Go's `raw`).
fn with_list(chunk: &[u8], list: &[u8]) -> Vec<u8> {
    let end = chunk.len() - 4 - INDEX_DICT_TRAILER.len() - 1;
    let mut b = [&chunk[..end], list].concat();
    set_chunk_len(&mut b);
    b
}

/// Ends `b` with the block size and trailer of a 0x41 chunk, and sets its chunk length.
fn end_chunk(mut b: Vec<u8>) -> Vec<u8> {
    let size = (b.len() + 4 + INDEX_DICT_TRAILER.len()) as u32;
    b.extend_from_slice(&size.to_le_bytes());
    b.extend_from_slice(INDEX_DICT_TRAILER);
    set_chunk_len(&mut b);
    b
}

/// The 0x41 index of the streams `ss` with entries at the compressed offsets `cs`, 1 MiB apart,
/// and the compressed size `csize`, -1 for unknown (Go's `testIndexBytes`).
fn index41(csize: i64, ss: &[Raw], cs: &[u64]) -> Vec<u8> {
    let mut ix = Index {
        est_block_uncomp: 1 << 20,
        ..Index::default()
    };
    for (k, &c) in cs.iter().enumerate() {
        ix.offsets.push(OffsetPair {
            compressed: c,
            uncompressed: (k as u64) << 20,
        });
    }
    let mut b = Vec::new();
    ix.append_to(&mut b, Some((cs.len() as u64) << 20), wire_to_opt(csize))
        .unwrap();
    // A 0x41 chunk without streams has no entries, so the 0x40 chunk takes its header.
    b[0] = CHUNK_TYPE_INDEX_DICT;
    b[4..][..INDEX_DICT_HEADER.len()].copy_from_slice(INDEX_DICT_HEADER);
    let end = b.len() - 4 - INDEX_TRAILER.len();
    end_chunk([&b[..end], &stream_list(ss)].concat())
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn load(index: &[u8]) -> Index {
    let mut ix = Index::default();
    ix.load(index).unwrap();
    ix
}

/// Streams at 0, 200 and 900: with a 0x21 chunk of 50 bytes, without a dictionary, and with a
/// 0x22 chunk, SIMD blocks and bits 4-5 set. Their identifiers and dictionary chunks end at 61,
/// 210 and 923 (Go's `TestIndexStreams`).
fn test_streams() -> Vec<Raw> {
    vec![
        raw(0, b"\x86\x01", Some((0x0123_4567_89ab_cdef, 50))),
        raw(200, b"\x46", None),
        raw(900, b"\xf6\x01", Some((u64::MAX, 0))),
    ]
}

/// Go's `testIndexBytes(-1, ss, 0, 61, 210, 500, 923)` of `test_streams`, and its `Index.JSON`,
/// as a Go test printed them at Go 9a8a7ce (`_helpers/dictgo/gen/zz_rsoracle_test.go`).
const GO_INDEX: &str = "414500006d5a494478008080800501808080010a000085ff3f93fe1feffc0fadfc0706008601efcdab896745230164900346880ef601ffffffffffffffff0049000000007844495a6d";
const GO_JSON: &str = r#"{
  "total_uncompressed": 5242880,
  "total_compressed": -1,
  "offsets": [
    {
      "compressed": 0,
      "uncompressed": 0
    },
    {
      "compressed": 61,
      "uncompressed": 1048576
    },
    {
      "compressed": 210,
      "uncompressed": 2097152
    },
    {
      "compressed": 500,
      "uncompressed": 3145728
    },
    {
      "compressed": 923,
      "uncompressed": 4194304
    }
  ],
  "streams": [
    {
      "offset": 0,
      "max_block_size": 65536,
      "dict_id": "0123-4567-89ab-cdef",
      "dict_size": 50
    },
    {
      "offset": 200,
      "max_block_size": 65536,
      "simd": true
    },
    {
      "offset": 900,
      "max_block_size": 65536,
      "simd": true,
      "dict_id": "ffff-ffff-ffff-ffff"
    }
  ],
  "est_block_uncompressed": 1048576
}"#;

/// Ports `TestIndexStreams`: indexes that list streams are stored in chunk 0x41 and load as they
/// were, as Go writes and reads them.
#[test]
fn index_streams_round_trip() {
    let ss = test_streams();
    let b = index41(-1, &ss, &[0, 61, 210, 500, 923]);
    assert_eq!(b, hex(GO_INDEX));
    // A reused index gets the streams of the index it loads.
    let mut got = Index::default();
    got.list_stream(StreamInfo::new(9, &[6]).unwrap());
    assert!(got.load(&b).unwrap().is_empty());
    type Fields<'a> = (u64, usize, bool, Option<u64>, Option<usize>, &'a [u8]);
    let want: Vec<Fields> = vec![
        (
            0,
            64 << 10,
            false,
            Some(0x0123_4567_89ab_cdef),
            Some(50),
            b"\x86\x01",
        ),
        (200, 64 << 10, true, None, None, b"\x46"),
        (900, 64 << 10, true, Some(u64::MAX), None, b"\xf6\x01"),
    ];
    let streams: Vec<Fields> = got
        .streams()
        .iter()
        .map(|s| {
            (
                s.offset(),
                s.max_block_size(),
                s.simd(),
                s.dict_id(),
                s.dict_chunk_size(),
                s.identifier(),
            )
        })
        .collect();
    assert_eq!(streams, want);
    assert_eq!(got.offsets().len(), 5);
    let mut again = Vec::new();
    got.append_to(&mut again, got.total_uncompressed, got.total_compressed)
        .unwrap();
    assert_eq!(again, b, "index changed in a round trip");
    assert_eq!(got.to_json(), GO_JSON);

    for (off, k) in [
        (0, 0),
        ((1 << 20) - 1, 0),
        (1 << 20, 0),
        (2 << 20, 1),
        ((3 << 20) + 5, 1),
        ((4 << 20) + 7, 2),
    ] {
        let e = got.find_entry(off).unwrap();
        assert!(
            e.stream.is_some_and(|s| std::ptr::eq(s, &got.streams()[k])),
            "find_entry({off}): {e:?}, want stream {k}"
        );
        assert_eq!(e.uncompressed, off >> 20 << 20);
        assert_eq!(got.find(off).compressed, e.compressed);
    }
    let mut loaded = Index::default();
    loaded
        .load_stream(&mut Cursor::new([&b"a stream"[..], &b].concat()))
        .unwrap();
    assert_eq!(loaded.streams(), got.streams());

    // Header removal and restoration, as Go does them.
    let empty = index41(-1, &[], &[]);
    assert_eq!(
        empty,
        hex("411900006d5a494478000001808080010000001d000000007844495a6d")
    );
    for (x, slim) in [
        (
            &b,
            "8080800501808080010a000085ff3f93fe1feffc0fadfc0706008601efcdab896745230164900346880ef601ffffffffffffffff00",
        ),
        (&empty, "000180808001000000"),
    ] {
        let s = remove_index_headers(x).expect("remove_index_headers");
        assert_eq!(s, hex(slim));
        assert_eq!(&restore_index_headers(s), x);
    }

    // A 0x40 index lists no streams, also when loaded after a 0x41 index.
    let mut plain = Index {
        offsets: got.offsets.clone(),
        est_block_uncomp: 1 << 20,
        ..Index::default()
    };
    let mut pb = Vec::new();
    plain.append_to(&mut pb, Some(5 << 20), None).unwrap();
    got.load(&pb).unwrap();
    assert_eq!(pb[0], CHUNK_TYPE_INDEX);
    assert!(got.streams().is_empty() && !got.list_streams);
    let e = got.find_entry(3 << 20).unwrap();
    assert_eq!((e.compressed, e.stream), (500, None));
    // Restoring a 0x40 index keeps it one.
    assert_eq!(
        restore_index_headers(remove_index_headers(&pb).unwrap()),
        pb
    );
}

/// Ports the tables of `TestIndexStreams` and of the reference's `TestLoadIndexDict`: `load`
/// rejects each case of `SPEC_DICT.md` A.3 for indexes, with the error kinds of Go's errors.
#[test]
fn index_streams_checks() {
    use io::ErrorKind::{InvalidData as Corrupt, UnexpectedEof, Unsupported};
    let ss = test_streams();
    let es = [0, 61, 210, 500, 923];
    let b = index41(-1, &ss, &es);
    let mut plain = load(&b);
    plain.list_streams = false;
    let mut pb = Vec::new();
    plain.append_to(&mut pb, Some(5 << 20), None).unwrap();
    let with = |k: usize, f: &dyn Fn(&mut Raw)| {
        let mut s = ss.clone();
        f(&mut s[k]);
        s
    };
    let size = |n| move |s: &mut Raw| s.dict = Some((1, n));
    // n streams without dictionaries, 20 bytes apart.
    let many = |n: i64| (0..n).map(|k| raw(k * 20, &[6], None)).collect::<Vec<_>>();
    let cut = |list: &[u8]| with_list(&index41(-1, &[], &[]), list);
    let max_chunk = (CHUNK_HEADER_SIZE + MAX_USER_CHUNK_SIZE) as i64;
    let one_dict = |size| vec![raw(0, b"\x86\x01", Some((7, size)))];
    let same_id = |size| move |s: &mut Raw| s.dict = Some((0x0123_4567_89ab_cdef, size));
    let edit = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut x = b.clone();
        f(&mut x);
        x
    };
    let mut cases: Vec<(&str, Vec<u8>, Option<io::ErrorKind>)> = vec![
        (
            "compressed size above the last offset",
            index41(901, &ss, &es),
            None,
        ),
        ("no streams and no entries", index41(-1, &[], &[]), None),
        (
            "one ID in a 0x21 and a 0x22 chunk",
            index41(-1, &with(2, &same_id(0)), &[61, 923]),
            None,
        ),
        (
            "one ID in two 0x21 chunks",
            index41(-1, &with(2, &same_id(50)), &[61, 961]),
            None,
        ),
        // A dictionary with a comment has the ID of the one without.
        (
            "one ID with two sizes",
            index41(-1, &with(2, &same_id(51)), &[61, 962]),
            None,
        ),
        ("size 14", index41(-1, &with(0, &size(14)), &[25]), None),
        (
            "the largest size",
            index41(-1, &one_dict(max_chunk), &[]),
            None,
        ),
        (
            "a start that ends at the next stream",
            index41(-1, &with(0, &size(189)), &[0, 200]),
            None,
        ),
        (
            "0x41 with the header of 0x40",
            [&[CHUNK_TYPE_INDEX_DICT][..], &pb[1..]].concat(),
            Some(Unsupported),
        ),
        (
            "0x40 with the header of 0x41",
            [&[CHUNK_TYPE_INDEX][..], &b[1..]].concat(),
            Some(Unsupported),
        ),
        (
            "0x41 with the trailer of 0x40",
            [&b[..b.len() - 6], INDEX_TRAILER].concat(),
            Some(Corrupt),
        ),
        (
            "more entries than bytes",
            end_chunk(
                [
                    &[CHUNK_TYPE_INDEX_DICT, 0, 0, 0][..],
                    INDEX_DICT_HEADER,
                    &varints(&[1 << 30, -1, 0, 65536]),
                    &[0],
                ]
                .concat(),
            ),
            Some(Corrupt),
        ),
        ("-1 streams", cut(&varints(&[-1])), Some(Corrupt)),
        (
            "number of streams above 64 bits",
            cut(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 2]),
            Some(Corrupt),
        ),
        ("no number of streams", cut(&[]), Some(Corrupt)),
        (
            "more streams than bytes",
            cut(&varints(&[3, 0, 6, 20])),
            Some(Corrupt),
        ),
        ("position missing", cut(&varints(&[1])), Some(Corrupt)),
        ("identifier missing", cut(&varints(&[1, 0])), Some(Corrupt)),
        ("extension byte missing", cut(&[2, 0, 0x86]), Some(Corrupt)),
        ("ID cut short", cut(&[2, 0, 0x86, 1, 2, 3]), Some(Corrupt)),
        (
            "size missing",
            cut(&[&[2, 0, 0x86, 1][..], &[0; 8]].concat()),
            Some(Corrupt),
        ),
        (
            "trailer missing",
            cut(&stream_list(&ss)),
            Some(UnexpectedEof),
        ),
        (
            "trailer after the chunk",
            edit(&|x| {
                let n = x.len() - 4 - 6;
                x[1..4].copy_from_slice(&(n as u32).to_le_bytes()[..3]);
            }),
            Some(UnexpectedEof),
        ),
        (
            "a byte after the trailer",
            edit(&|x| {
                x.push(0);
                set_chunk_len(x);
            }),
            Some(Corrupt),
        ),
        (
            "block size one more",
            edit(&|x| {
                let at = x.len() - 10;
                x[at] += 1;
            }),
            Some(Corrupt),
        ),
        (
            "negative position",
            index41(-1, &with(0, &|s| s.pos = -1), &[]),
            Some(Corrupt),
        ),
        (
            "equal positions",
            index41(-1, &with(1, &|s| s.pos = 900), &[]),
            Some(Corrupt),
        ),
        (
            "positions down",
            index41(-1, &with(2, &|s| s.pos = 100), &[]),
            Some(Corrupt),
        ),
        (
            "position at the compressed size",
            index41(900, &ss, &[]),
            Some(Corrupt),
        ),
        (
            "0x21 chunk past the next stream",
            index41(-1, &with(0, &size(190)), &[]),
            Some(Corrupt),
        ),
        (
            "identifier past the next stream",
            index41(-1, &with(2, &|s| s.pos = 205), &[]),
            Some(Corrupt),
        ),
        (
            "block size 14",
            index41(-1, &with(1, &|s| s.id = vec![0x0e]), &[]),
            Some(Corrupt),
        ),
        (
            "extension byte without flags",
            index41(-1, &with(1, &|s| s.id = vec![0x86, 0]), &[]),
            Some(Corrupt),
        ),
        (
            "reserved flag",
            index41(-1, &with(0, &|s| s.id = vec![0x86, 3]), &[]),
            Some(Unsupported),
        ),
        (
            "flag in extension byte 2",
            index41(-1, &with(0, &|s| s.id = vec![0x86, 0x81, 1]), &[]),
            Some(Unsupported),
        ),
        (
            "identifier above 16 bytes",
            index41(
                -1,
                &with(0, &|s| {
                    s.id = [&[0x86, 0x81][..], &[0x80; 9], &[1]].concat()
                }),
                &[],
            ),
            Some(Unsupported),
        ),
        (
            "size 13",
            index41(-1, &with(0, &size(13)), &[]),
            Some(Corrupt),
        ),
        (
            "size 1",
            index41(-1, &with(0, &size(1)), &[]),
            Some(Corrupt),
        ),
        (
            "negative size",
            index41(-1, &with(0, &size(-1)), &[]),
            Some(Corrupt),
        ),
        (
            "size above the chunk limit",
            index41(-1, &one_dict(max_chunk + 1), &[]),
            Some(Corrupt),
        ),
        (
            "entry before the first stream",
            index41(-1, &with(0, &|s| s.pos = 10), &[5]),
            Some(Corrupt),
        ),
        (
            "stored entry at 0 without a stream there",
            index41(-1, &ss[1..], &[0]),
            Some(Corrupt),
        ),
        (
            "entry in an identifier",
            index41(-1, &ss, &[1]),
            Some(Corrupt),
        ),
        (
            "entry at a 0x21 chunk",
            index41(-1, &ss, &[11]),
            Some(Corrupt),
        ),
        (
            "entry at the end of a 0x21 chunk",
            index41(-1, &ss, &[60]),
            Some(Corrupt),
        ),
        (
            "entry at the end of an identifier",
            index41(-1, &ss, &[209]),
            Some(Corrupt),
        ),
        (
            "entry at a 0x22 chunk",
            index41(-1, &ss, &[911]),
            Some(Corrupt),
        ),
        (
            "entry at the end of a 0x22 chunk",
            index41(-1, &ss, &[922]),
            Some(Corrupt),
        ),
    ];
    // Too slow under Miri.
    if !cfg!(miri) {
        cases.push(("131072 streams", index41(-1, &many(131072), &[]), None));
        cases.push((
            "131073 streams",
            index41(-1, &many(131073), &[]),
            Some(Corrupt),
        ));
    }
    for (name, chunk, want) in cases {
        let got = Index::default()
            .load(&chunk)
            .map(drop)
            .map_err(|e| e.kind());
        assert_eq!(got, want.map_or(Ok(()), Err), "{name}");
    }
}

/// Ports `TestIndexLoadChunkEnd`: an index chunk ends with its block size and trailer
/// (`SPEC.md` 4.12), so a chunk that holds more bytes, such as the next chunk, is corrupt.
#[test]
fn index_load_chunk_end() {
    let with_dict = index41(-1, &test_streams(), &[0, 61, 210, 500, 923]);
    // No uncompressed offsets, and one compressed offset.
    let plain =
        restore_index_headers(&[&varints(&[1 << 20, -1, 1 << 20, 1])[..], &[0, 0]].concat());
    assert_eq!(plain[0], CHUNK_TYPE_INDEX);
    // `chunk` with `extra` after it in the chunk, and the block size moved by `more`.
    let grow = |chunk: &[u8], extra: &[u8], more: i32| {
        let mut b = [chunk, extra].concat();
        set_chunk_len(&mut b);
        let at = chunk.len() - 10;
        let size = u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        b[at..at + 4].copy_from_slice(&size.wrapping_add_signed(more).to_le_bytes());
        b
    };
    for chunk in [&plain, &with_dict] {
        for (name, b, ok) in [
            ("valid", chunk.clone(), true),
            ("the next chunk", grow(chunk, &[0xfe, 0, 0, 0], 0), false),
            ("a byte", grow(chunk, &[0], 0), false),
            ("a byte in the block size", grow(chunk, &[0], 1), false),
            ("block size too large", grow(chunk, &[], 1), false),
            ("block size too small", grow(chunk, &[], -1), false),
        ] {
            let got = Index::default().load(&b).map(drop).map_err(|e| e.kind());
            let want = if ok {
                Ok(())
            } else {
                Err(io::ErrorKind::InvalidData)
            };
            assert_eq!(got, want, "{:#x}, {name}", chunk[0]);
        }
    }
}

/// A joined index has the entries and streams of the indexes it joins. Entries in the data of an
/// index that lists no streams have none, nor have the implicit entries at the start of an
/// index's data, unless a listed stream starts there.
#[test]
fn join_entries() {
    let ss = test_streams();
    // A 0x40 index of 2 entries over 1000 bytes.
    let mut first = Index {
        est_block_uncomp: 1 << 20,
        total_uncompressed: Some(2 << 20),
        total_compressed: Some(1000),
        ..Index::default()
    };
    first.offsets = [(0, 0), (500, 1 << 20)]
        .map(|(compressed, uncompressed)| OffsetPair {
            compressed,
            uncompressed,
        })
        .into();
    let second = load(&index41(2000, &ss[1..], &[210, 500, 923]));
    let third = load(&index41(1000, &ss[..1], &[0, 61]));
    let j = join(&[(first, 0), (second, 1000), (third, 3000)], 4000, 7).unwrap();
    let offs: Vec<_> = j
        .offsets()
        .iter()
        .map(|o| (o.compressed, o.uncompressed >> 20))
        .collect();
    // The implicit entries at 1000 and 3000 make way for the stored ones at the same uncompressed
    // offsets.
    assert_eq!(
        offs,
        [
            (0, 0),
            (500, 1),
            (1210, 2),
            (1500, 3),
            (1923, 4),
            (3000, 5),
            (3061, 6)
        ]
    );
    let streams: Vec<_> = j.streams().iter().map(StreamInfo::offset).collect();
    assert_eq!(streams, [1200, 1900, 3000]);
    assert!(j.list_streams);
    assert_eq!(
        (j.total_uncompressed(), j.total_compressed()),
        (Some(7 << 20), Some(4000))
    );
    let want = [
        None,
        None,
        Some(1200),
        Some(1200),
        Some(1900),
        Some(3000),
        Some(3000),
    ];
    for (k, want) in want.into_iter().enumerate() {
        let e = j.find_entry((k as u64) << 20).unwrap();
        assert_eq!(e.stream.map(StreamInfo::offset), want, "entry {k}");
    }

    // The data of the second index starts before its first listed stream.
    let first = load(&index41(2000, &ss[1..], &[500, 923]));
    let mut second = load(&index41(1000, &ss[1..2], &[210]));
    second.offsets[0].uncompressed = 1 << 20;
    second.total_uncompressed = Some(2 << 20);
    let j = join(&[(first, 0), (second, 2000)], 3000, 3).unwrap();
    let offs: Vec<_> = j.offsets().iter().map(|o| o.compressed).collect();
    assert_eq!(offs, [500, 923, 2000, 2210]);
    assert_eq!(j.find_entry(2 << 20).unwrap().stream, None);
    let e = j.find_entry(3 << 20).unwrap();
    assert_eq!(e.stream.map(StreamInfo::offset), Some(2200));
    // Entries past the data of their index are corrupt.
    let bad = load(&index41(900, &ss[..2], &[0, 950]));
    assert!(join(&[(bad, 0)], 900, 2).is_err());
    // As is an entry without a listed stream, which only `add` can make, also in an index that
    // lists none.
    for ss in [&ss[1..], &[]] {
        let mut ix = load(&index41(-1, ss, &[]));
        ix.add(100, 0).unwrap();
        let e = ix.find_entry(0).unwrap_err();
        assert_eq!(
            e.kind(),
            io::ErrorKind::InvalidData,
            "{} streams: {e}",
            ss.len()
        );
    }
}

// ---- index_stream on streams with dictionary chunks ----

fn chunk(typ: u8, data: &[u8]) -> Vec<u8> {
    let mut b = [&[typ, 0, 0, 0][..], data].concat();
    set_chunk_len(&mut b);
    b
}

/// A stream identifier with the stream info byte `info` and the extension bytes `ext`.
fn ident(info: u8, ext: &[u8]) -> Vec<u8> {
    chunk(
        CHUNK_TYPE_STREAM_IDENTIFIER,
        &[MAGIC_BODY_MINLZ, &[info], ext].concat(),
    )
}

/// Identifiers of streams of 64 KiB blocks: without a dictionary, with one, and with one and
/// SIMD blocks.
fn plain_id() -> Vec<u8> {
    ident(6, &[])
}

fn dict_id() -> Vec<u8> {
    ident(0x86, &[1])
}

fn simd_dict_id() -> Vec<u8> {
    ident(0xc6, &[1])
}

fn eof(size: u64) -> Vec<u8> {
    let mut b = Vec::new();
    put_uvarint(&mut b, size);
    chunk(CHUNK_TYPE_EOF, &b)
}

/// An uncompressed chunk of `n` bytes, with a CRC that index_stream doesn't check.
fn stored(n: usize) -> Vec<u8> {
    chunk(CHUNK_TYPE_UNCOMPRESSED_DATA, &vec![0; CHECKSUM_SIZE + n])
}

/// A MinLZ chunk with a block of type `typ` and decoded size `n`, whose body index_stream doesn't
/// read.
fn minlz(typ: u8, n: usize) -> Vec<u8> {
    let mut b = vec![0; CHECKSUM_SIZE];
    put_uvarint(&mut b, u64::from(typ) << 24 | n as u64);
    b.extend_from_slice(&[0; 10]);
    chunk(CHUNK_TYPE_MINLZ_COMPRESSED_DATA, &b)
}

/// A SIMD chunk with a block of type `typ` and decoded size `n`.
fn simd_chunk(typ: u8, n: usize) -> Vec<u8> {
    let mut b = vec![0; SIMD_HASH_SIZE];
    put_uvarint(&mut b, u64::from(typ) << 24 | n as u64);
    b.extend_from_slice(&[0; 10]);
    chunk(CHUNK_TYPE_MINLZ_SIMD, &b)
}

/// Dictionaries of 1000 bytes of content, the second with an empty phrase book too.
fn test_dicts() -> (Dict, Dict) {
    let content = [b'a'; 1000];
    let mut b = vec![0; 8];
    b.push(1 << 2);
    let mut book = Vec::new();
    crate::block::encode_uncompressed(&mut book, &[0, 0]);
    put_uvarint(&mut b, book.len() as u64);
    b.extend_from_slice(&book);
    crate::block::encode_uncompressed(&mut b, &content);
    let id = crate::xxh3::hash(&b[8..]);
    b[..8].copy_from_slice(&id.to_le_bytes());
    let phrases = Dict::parse(&b).unwrap();
    assert!(phrases.phrases().is_some());
    (Dict::from_content(&content, None).unwrap(), phrases)
}

fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

/// `index_stream` checks the stream structure that `SPEC_DICT.md` A.3 adds, and the block sizes
/// and EOF chunks as Go's rewritten `IndexStream` does, and non-skippable chunks. The streams have
/// 64 KiB blocks.
#[test]
#[cfg_attr(miri, ignore = "16 MiB index_stream buffers are slow under miri")]
fn index_stream_dict_checks() {
    use io::ErrorKind::{InvalidData as Corrupt, Unsupported};
    let (d, p) = test_dicts();
    let (id, sid, pid, simd_id) = (dict_id(), simd_dict_id(), plain_id(), ident(0x46, &[]));
    let embed = chunk(CHUNK_TYPE_DICT, d.bare());
    let by_id = chunk(CHUNK_TYPE_DICT_ID, &d.id().to_le_bytes());
    let phrases = chunk(CHUNK_TYPE_DICT, p.bare());
    let max = 64 << 10;
    // A sidecar's reference to the dictionary chunk of a stream of blocks of `size`.
    let reference = |size: u64| {
        let mut b = Vec::new();
        put_uvarint(&mut b, 5);
        put_uvarint(&mut b, size);
        chunk(CHUNK_TYPE_REMOTE_BLOCK_REF, &b)
    };
    let search = chunk(CHUNK_TYPE_SEARCH_INFO, &[1, 2, 3]);
    let mut bad_dict = d.bare().to_vec();
    *bad_dict.last_mut().unwrap() ^= 1;
    let mut later_dict = d.bare().to_vec();
    later_dict[8] |= 1 << 4;
    let later_id = crate::xxh3::hash(&later_dict[8..]);
    later_dict[..8].copy_from_slice(&later_id.to_le_bytes());
    // Ok(whether the index lists streams), or the error.
    let cases: Vec<(&str, Vec<u8>, core::result::Result<bool, io::ErrorKind>)> = vec![
        (
            "embedded",
            cat(&[
                &id,
                &embed,
                &minlz(3, 4000),
                &minlz(0, 4000),
                &stored(100),
                &eof(8100),
            ]),
            Ok(true),
        ),
        (
            "by ID",
            cat(&[
                &id,
                &by_id,
                &minlz(5, 4000),
                &minlz(3, max - 1),
                &eof(max as u64 + 3999),
            ]),
            Ok(true),
        ),
        (
            "SIMD",
            cat(&[
                &sid,
                &embed,
                &simd_chunk(2, 4000),
                &simd_chunk(1, max),
                &eof(max as u64 + 4000),
            ]),
            Ok(true),
        ),
        (
            "phrase book",
            cat(&[&sid, &phrases, &simd_chunk(4, 4000), &eof(4000)]),
            Ok(true),
        ),
        (
            "phrase book, MinLZ",
            cat(&[&id, &phrases, &minlz(5, 4000), &eof(4000)]),
            Ok(true),
        ),
        (
            "content and block at the block size",
            cat(&[&id, &embed, &minlz(3, max - 1000), &eof(max as u64 - 1000)]),
            Ok(true),
        ),
        // Indexes of streams with a dictionary list streams, also none.
        (
            "empty streams",
            cat(&[&pid, &eof(0), &eof(0), &id, &by_id, &eof(0)]),
            Ok(true),
        ),
        (
            "no size in EOF chunks",
            cat(&[
                &pid,
                &stored(10),
                &chunk(CHUNK_TYPE_EOF, &[]),
                &chunk(CHUNK_TYPE_EOF, &[]),
            ]),
            Ok(false),
        ),
        (
            "sidecar",
            cat(&[
                &id,
                &search,
                &search,
                &reference(max as u64),
                &chunk(0x45, &[1]),
                &eof(0),
            ]),
            Ok(false),
        ),
        (
            "sidecar at the end",
            cat(&[&id, &reference(max as u64)]),
            Ok(false),
        ),
        // A dictionary chunk directly follows an identifier with the flag, and appears nowhere else.
        ("identifier at the end", id.clone(), Err(Corrupt)),
        (
            "no dictionary chunk",
            cat(&[&id, &minlz(0, 100), &eof(100)]),
            Err(Corrupt),
        ),
        (
            "EOF chunk for the dictionary chunk",
            cat(&[&id, &eof(0)]),
            Err(Corrupt),
        ),
        (
            "padding before the dictionary chunk",
            cat(&[&id, &chunk(0xfe, &[0]), &embed]),
            Err(Corrupt),
        ),
        (
            "dictionary chunk without the flag",
            cat(&[&pid, &embed, &eof(0)]),
            Err(Corrupt),
        ),
        (
            "two dictionary chunks",
            cat(&[&id, &embed, &by_id]),
            Err(Corrupt),
        ),
        (
            "dictionary chunk after a block",
            cat(&[&id, &embed, &stored(10), &by_id]),
            Err(Corrupt),
        ),
        (
            "dictionary chunk after an EOF chunk",
            cat(&[&id, &embed, &eof(0), &by_id]),
            Err(Corrupt),
        ),
        (
            "short 0x22 chunk",
            cat(&[&id, &chunk(CHUNK_TYPE_DICT_ID, &[0; 7])]),
            Err(Corrupt),
        ),
        (
            "long 0x22 chunk",
            cat(&[&id, &chunk(CHUNK_TYPE_DICT_ID, &[0; 9])]),
            Err(Corrupt),
        ),
        (
            "0x21 chunk shorter than an ID",
            cat(&[&id, &chunk(CHUNK_TYPE_DICT, &[0; 7])]),
            Err(Corrupt),
        ),
        (
            "invalid dictionary",
            cat(&[&id, &chunk(CHUNK_TYPE_DICT, &bad_dict)]),
            Err(Corrupt),
        ),
        (
            "dictionary with a reserved flag",
            cat(&[&id, &chunk(CHUNK_TYPE_DICT, &later_dict)]),
            Err(Unsupported),
        ),
        // Blocks of types 2-5 need a dictionary, with a phrase book for 4 and 5, and fit it in the
        // block size.
        (
            "type 3 without a dictionary",
            cat(&[&pid, &minlz(3, 100), &eof(100)]),
            Err(Corrupt),
        ),
        (
            "type 2 without a dictionary",
            cat(&[&simd_id, &simd_chunk(2, 100), &eof(100)]),
            Err(Corrupt),
        ),
        (
            "type 5 without a phrase book",
            cat(&[&id, &embed, &minlz(5, 100), &eof(100)]),
            Err(Corrupt),
        ),
        (
            "type 4 without a phrase book",
            cat(&[&sid, &embed, &simd_chunk(4, 100), &eof(100)]),
            Err(Corrupt),
        ),
        (
            "type 2 in a MinLZ chunk",
            cat(&[&id, &embed, &minlz(2, 100), &eof(100)]),
            Err(Corrupt),
        ),
        (
            "type 3 in a SIMD chunk",
            cat(&[&sid, &embed, &simd_chunk(3, 100), &eof(100)]),
            Err(Corrupt),
        ),
        (
            "type 6",
            cat(&[&id, &embed, &minlz(6, 100), &eof(100)]),
            Err(Corrupt),
        ),
        (
            "content and block above the block size",
            cat(&[&id, &embed, &minlz(3, max - 999), &eof(max as u64 - 999)]),
            Err(Corrupt),
        ),
        (
            "content and SIMD block above the block size",
            cat(&[
                &sid,
                &embed,
                &simd_chunk(2, max - 999),
                &eof(max as u64 - 999),
            ]),
            Err(Corrupt),
        ),
        (
            "SIMD chunk without the flag",
            cat(&[&id, &embed, &simd_chunk(2, 100), &eof(100)]),
            Err(Corrupt),
        ),
        // Blocks fit the block size of the identifier, also without a dictionary.
        (
            "block above the block size",
            cat(&[&pid, &minlz(0, max + 1), &eof(max as u64 + 1)]),
            Err(Corrupt),
        ),
        (
            "SIMD block above the block size",
            cat(&[&simd_id, &simd_chunk(1, max + 1), &eof(max as u64 + 1)]),
            Err(Corrupt),
        ),
        (
            "stored block above the block size",
            cat(&[&pid, &stored(max + 1), &eof(max as u64 + 1)]),
            Err(Corrupt),
        ),
        // Streams end with their EOF chunk, which has their size, and no block follows it.
        (
            "identifier before the EOF chunk",
            cat(&[&pid, &stored(10), &pid, &stored(10), &eof(10)]),
            Err(Corrupt),
        ),
        (
            "block after the EOF chunk",
            cat(&[&pid, &stored(10), &eof(10), &minlz(0, 100)]),
            Err(Corrupt),
        ),
        (
            "stored block after the EOF chunk",
            cat(&[&id, &by_id, &stored(10), &eof(10), &stored(10)]),
            Err(Corrupt),
        ),
        (
            "EOF chunk with another size",
            cat(&[&pid, &stored(10), &eof(9)]),
            Err(Corrupt),
        ),
        (
            "EOF chunk with a size after an EOF chunk",
            cat(&[&pid, &stored(10), &eof(10), &eof(10)]),
            Err(Corrupt),
        ),
        // A sidecar has its reference to the dictionary chunk after only 0x44 chunks.
        (
            "sidecar reference of another block size",
            cat(&[&id, &reference(max as u64 / 2), &eof(0)]),
            Err(Corrupt),
        ),
        (
            "sidecar without its reference",
            cat(&[&id, &search, &eof(0)]),
            Err(Corrupt),
        ),
        (
            "dictionary chunk after search info",
            cat(&[&id, &search, &embed]),
            Err(Corrupt),
        ),
        (
            "block in a sidecar",
            cat(&[&id, &reference(max as u64), &stored(10)]),
            Err(Corrupt),
        ),
        (
            "block in a sidecar before its reference",
            cat(&[&id, &search, &stored(10)]),
            Err(Corrupt),
        ),
        // No callback reads non-skippable chunks, which are corrupt outside a stream (SPEC.md
        // 4.6), as after the reference of a sidecar.
        (
            "reserved chunk",
            cat(&[&pid, &chunk(0x04, &[0]), &eof(0)]),
            Err(Unsupported),
        ),
        (
            "reserved chunk after the EOF chunk",
            cat(&[&pid, &eof(0), &chunk(0x04, &[0])]),
            Err(Corrupt),
        ),
        (
            "user chunk in a sidecar",
            cat(&[&id, &reference(max as u64), &chunk(0xc0, &[0]), &eof(0)]),
            Err(Corrupt),
        ),
        // Identifiers of later versions.
        (
            "long S2 identifier",
            chunk(CHUNK_TYPE_STREAM_IDENTIFIER, b"S2sTwO\x00"),
            Err(Unsupported),
        ),
        (
            "reserved extension flag",
            cat(&[&ident(0x86, &[2]), &eof(0)]),
            Err(Unsupported),
        ),
    ];
    for (name, stream, want) in cases {
        let got = index_stream(&stream[..]).map(|b| load(&b).list_streams);
        assert_eq!(got.map_err(|e| e.kind()), want, "{name}");
    }
}

/// The streams `index_stream` lists: those of entries, with their identifiers and dictionary
/// chunks, but not S2 and Snappy streams, whose entries it drops (Go's `TestReadSeekerDict` and
/// `TestIndexStreamUnlisted`).
#[test]
#[cfg_attr(miri, ignore = "16 MiB index_stream buffers are slow under miri")]
fn index_stream_lists_streams() {
    let (d, p) = test_dicts();
    let embed = |d: &Dict| chunk(CHUNK_TYPE_DICT, d.bare());
    let by_id = |d: &Dict| chunk(CHUNK_TYPE_DICT_ID, &d.id().to_le_bytes());
    let blocks = |n: usize| stored(1000).repeat(n);
    let s2 = chunk(CHUNK_TYPE_STREAM_IDENTIFIER, MAGIC_BODY_S2);
    let snappy = chunk(CHUNK_TYPE_STREAM_IDENTIFIER, MAGIC_BODY_SNAPPY);
    type Listed = Option<(Option<u64>, Option<usize>, bool)>;
    // The streams, and if listed, their dictionary ID and chunk size and SIMD flag.
    let parts: Vec<(Vec<u8>, Listed)> = vec![
        (cat(&[&s2, &blocks(3)]), None),
        (
            cat(&[&dict_id(), &embed(&d), &blocks(3), &eof(3000)]),
            Some((Some(d.id()), Some(4 + d.bare().len()), false)),
        ),
        // An empty stream, and a stream without blocks, have no entries.
        (eof(0), None),
        (cat(&[&dict_id(), &embed(&p), &eof(0)]), None),
        (
            cat(&[&simd_dict_id(), &by_id(&p), &blocks(2), &eof(2000)]),
            Some((Some(p.id()), None, true)),
        ),
        (
            cat(&[&plain_id(), &blocks(2), &eof(2000)]),
            Some((None, None, false)),
        ),
        (cat(&[&snappy, &blocks(2)]), None),
        (
            cat(&[&dict_id(), &by_id(&d), &blocks(1)]),
            Some((Some(d.id()), None, false)),
        ),
    ];
    let stream: Vec<u8> = parts.iter().flat_map(|p| p.0.clone()).collect();
    let ix = load(&index_stream(&stream[..]).unwrap());
    let mut off = 0;
    let mut want = Vec::new();
    for (s, listed) in &parts {
        if let Some((id, size, simd)) = *listed {
            want.push((off, id, size, simd));
        }
        off += s.len() as u64;
    }
    let got: Vec<_> = ix
        .streams()
        .iter()
        .map(|s| (s.offset(), s.dict_id(), s.dict_chunk_size(), s.simd()))
        .collect();
    assert_eq!(got, want);
    // Every chunk of 1000 bytes is an entry, but those of S2 and Snappy streams are dropped.
    assert_eq!(ix.offsets().len(), 3 + 2 + 2 + 1);
    assert_eq!(ix.offsets()[0].uncompressed, 3000);
    assert_eq!(ix.total_uncompressed(), Some(13000));
    for e in ix.offsets() {
        let s = ix.find_entry(e.uncompressed).unwrap().stream.unwrap();
        assert!(s.offset() < e.compressed && e.compressed - s.offset() >= s.start_len());
    }

    // A stream embeds a dictionary without an entry, and a later one names it by ID: the first
    // stream fills the block estimate, so the short stream gets no entry, and isn't listed.
    let parts = [
        cat(&[&plain_id(), &stored(60000), &stored(100), &eof(60100)]),
        cat(&[&dict_id(), &embed(&d), &stored(100), &eof(100)]),
        cat(&[
            &dict_id(),
            &by_id(&d),
            &stored(60000),
            &stored(60000),
            &eof(120000),
        ]),
    ];
    let ix = load(&index_stream(&parts.concat()[..]).unwrap());
    let got: Vec<_> = ix.streams().iter().map(StreamInfo::offset).collect();
    assert_eq!(got, [0, (parts[0].len() + parts[1].len()) as u64]);
}

/// With more entries than an index holds, `index_stream` lists the streams of the entries it
/// keeps (Go's `listHeld`).
#[test]
#[cfg_attr(miri, ignore = "70000 streams are impractical under miri")]
fn index_stream_reduced() {
    let (d, _) = test_dicts();
    let by_id = chunk(CHUNK_TYPE_DICT_ID, &d.id().to_le_bytes());
    let one = cat(&[&dict_id(), &by_id, &stored(1), &eof(1)]);
    let n = 70000;
    let ix = load(&index_stream(&one.repeat(n)[..]).unwrap());
    assert!(ix.offsets().len() < MAX_INDEX_ENTRIES && ix.offsets().len() > n / 4);
    assert_eq!(ix.streams().len(), ix.offsets().len());
    for (s, e) in ix.streams().iter().zip(ix.offsets()) {
        assert_eq!(s.offset() + s.start_len(), e.compressed);
        assert_eq!(s.offset() % one.len() as u64, 0);
    }
}

/// Ports `TestIndexStreamEmptyChunks` for a stream with a dictionary: empty chunks add no
/// entries, also before the first block. `ReadSeeker::with_index` takes 0x41 chunks.
#[test]
#[cfg_attr(miri, ignore = "16 MiB index_stream buffers are slow under miri")]
fn index_stream_dict_empty_chunks() {
    let (d, _) = test_dicts();
    let start = cat(&[
        &dict_id(),
        &chunk(CHUNK_TYPE_DICT_ID, &d.id().to_le_bytes()),
    ]);
    let rest = cat(&[&stored(1000), &minlz(3, 2000), &eof(3000)]);
    let want = load(&index_stream(&cat(&[&start, &rest])[..]).unwrap());
    let empty = chunk(CHUNK_TYPE_UNCOMPRESSED_DATA, &[0; 4]);
    let got = load(&index_stream(&cat(&[&start, &empty, &empty, &rest])[..]).unwrap());
    let shift = 2 * empty.len() as u64;
    let offs: Vec<_> = want
        .offsets()
        .iter()
        .map(|o| (o.compressed + shift, o.uncompressed))
        .collect();
    let got_offs: Vec<_> = got
        .offsets()
        .iter()
        .map(|o| (o.compressed, o.uncompressed))
        .collect();
    assert_eq!((got_offs, got.streams()), (offs, want.streams()));
    assert_eq!(want.offsets().len(), 2);

    let mut idx = Vec::new();
    want.clone()
        .append_to(&mut idx, want.total_uncompressed(), want.total_compressed())
        .unwrap();
    assert_eq!(idx[0], CHUNK_TYPE_INDEX_DICT);
    for b in [&idx[..], remove_index_headers(&idx).unwrap()] {
        let rs = ReadSeeker::with_index(Reader::new(Cursor::new(Vec::new())), b).unwrap();
        assert_eq!(rs.index().streams(), want.streams());
    }
}

// ---- load_stream joins the indexes of concatenated streams (SPEC.md 4.12.1) ----

fn write_stream(data: &[u8], b: WriterBuilder) -> Vec<u8> {
    let mut w = b.build(Vec::new()).unwrap();
    w.write_all(data).unwrap();
    w.finish().unwrap()
}

/// `n` bytes of lines, different for each seed.
fn lines(n: usize, seed: u64) -> Vec<u8> {
    let mut b = Vec::with_capacity(n + 32);
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    while b.len() < n {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        b.extend_from_slice(format!("line {}: {:x}\n", b.len(), x % (1 << 12)).as_bytes());
    }
    b.truncate(n);
    b
}

/// Reads `want` from `file` with a `ReadSeeker`, around each entry of the index that
/// `load_stream` loads from it.
fn check_seeks(file: &[u8], want: &[u8]) {
    let mut rs = ReadSeeker::new(Reader::new(Cursor::new(file))).unwrap();
    assert_eq!(rs.index().total_uncompressed(), Some(want.len() as u64));
    let mut offs = vec![0, 1, want.len() - 1];
    for e in rs.index().offsets() {
        let u = e.uncompressed as usize;
        offs.extend([u.saturating_sub(1), u, u + 1, u + 70000]);
    }
    let mut got = vec![0; 1000];
    for off in offs.into_iter().filter(|&o| o < want.len()) {
        let n = rs.read_at(&mut got, off as u64).unwrap();
        assert_eq!(n, got.len().min(want.len() - off), "read_at({off})");
        assert!(got[..n] == want[off..off + n], "read_at({off}): mismatch");
    }
}

/// Fails the first read before offset `below`.
struct FailOnce {
    inner: Cursor<Vec<u8>>,
    below: u64,
    failed: bool,
}

impl Read for FailOnce {
    fn read(&mut self, p: &mut [u8]) -> io::Result<usize> {
        if !self.failed && self.inner.position() < self.below {
            self.failed = true;
            return Err(io::Error::other("transient"));
        }
        self.inner.read(p)
    }
}

impl Seek for FailOnce {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

/// Ports the parts of Go's `TestReadSeekerJoinIndexes` without dictionaries: `load_stream`
/// follows the indexes of concatenated streams back, and joins them.
#[test]
#[cfg_attr(miri, ignore = "MiB streams are impractical under miri")]
fn load_stream_joins() {
    let part = |n, seed, b: WriterBuilder| {
        let data = lines(n, seed);
        (write_stream(&data, b.block_size(64 << 10)), data)
    };
    let indexed = || WriterBuilder::new().append_index();
    let (a, da) = part(2500 << 10, 1, indexed());
    let (b, db) = part(300 << 10, 2, indexed());
    let (c, dc) = part(1500 << 10, 3, indexed().level(crate::Level::BalancedSimd));
    check_seeks(&cat(&[&a, &b, &c]), &cat(&[&da, &db, &dc]));

    // An index that index_stream makes joins too.
    let (x, dx) = part(300 << 10, 4, WriterBuilder::new());
    let file = cat(&[&a, &x]);
    let idx = index_stream(&file[..]).unwrap();
    check_seeks(&cat(&[&file, &idx, &c]), &cat(&[&da, &dx, &dc]));

    // The data of an index may start with an empty stream, which is only its EOF chunk, with or
    // without size 0.
    for e in [&[0x20, 0, 0, 0][..], &[0x20, 1, 0, 0, 0]] {
        let mid = cat(&[e, &x]);
        let idx = index_stream(&mid[..]).unwrap();
        check_seeks(&cat(&[&a, &mid, &idx, &c]), &cat(&[&da, &dx, &dc]));
    }
    // An EOF chunk with another size starts no stream, so the index there covers all data before.
    let mid = cat(&[&[0x20, 1, 0, 0, 5], &x]);
    let idx = index_stream(&cat(&[&[0x20, 1, 0, 0, 0], &x])[..]).unwrap();
    let mut ix = Index::default();
    ix.load_stream(&mut Cursor::new(cat(&[&a, &mid, &idx])))
        .unwrap();
    assert_eq!(ix.total_uncompressed(), Some(dx.len() as u64));

    // A load that fails on the index of the first stream leaves the index as it was.
    let mut ix = Index::default();
    ix.load_stream(&mut Cursor::new(&a)).unwrap();
    let before = ix.to_json();
    let mut flaky = FailOnce {
        inner: Cursor::new(cat(&[&a, &c])),
        below: a.len() as u64,
        failed: false,
    };
    ix.load_stream(&mut flaky).unwrap_err();
    assert_eq!(ix.to_json(), before);
    ix.load_stream(&mut flaky).unwrap();
    assert_eq!(ix.total_uncompressed(), Some((da.len() + dc.len()) as u64));

    // Without the index of the streams before, the last can't be placed.
    let (y, _) = part(1500 << 10, 5, WriterBuilder::new());
    for (name, file) in [
        ("no index", cat(&[&y, &c])),
        ("empty stream without an index", cat(&[&a, &eof(0), &c])),
    ] {
        let e = Index::default()
            .load_stream(&mut Cursor::new(file))
            .unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::Unsupported, "{name}: {e}");
        assert!(e.to_string().contains("have no index"), "{name}: {e}");
    }
    // The index before a stream must end where it starts: a trailer after a shorter index doesn't
    // make it end there.
    let idx = index_stream(&y[..]).unwrap();
    let trailer = cat(&[&((idx.len() + 10) as u32).to_le_bytes(), INDEX_TRAILER]);
    let e = Index::default()
        .load_stream(&mut Cursor::new(cat(&[&y, &idx, &trailer, &c])))
        .unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::InvalidData, "short index: {e}");
    // Without a compressed size, the index before a stream doesn't say where its streams start.
    let mut ix = load(&idx);
    let mut no_size = Vec::new();
    ix.append_to(&mut no_size, ix.total_uncompressed(), None)
        .unwrap();
    let e = Index::default()
        .load_stream(&mut Cursor::new(cat(&[&y, &no_size, &c])))
        .unwrap_err();
    assert!(e.to_string().contains("compressed size"), "{e}");
}

/// Indexes may list streams without entries, which count to the limit of a join too (Go's
/// `TestReadSeekerJoinIndexes`).
#[test]
#[cfg_attr(miri, ignore = "a million streams are impractical under miri")]
fn load_stream_join_limit() {
    let ss: Vec<_> = (0..MAX_INDEX_STREAMS as i64)
        .map(|k| raw(10 * k, &[0], None))
        .collect();
    let mut data = vec![0; 10 * ss.len()];
    data[..10].copy_from_slice(&ident(0, &[]));
    let link = cat(&[&data, &index41(data.len() as i64, &ss, &[])]);
    let file = link.repeat(16 * MAX_INDEX_ENTRIES / ss.len() + 1);
    let e = Index::default()
        .load_stream(&mut Cursor::new(file))
        .unwrap_err();
    assert!(e.to_string().contains("too many"), "{e}");
}

/// A join may list more streams than chunk 0x41 holds, which `append_to` then refuses to store,
/// as `load` would reject the chunk.
#[test]
#[cfg_attr(miri, ignore = "131,074 streams are impractical under miri")]
fn append_to_stream_limit() {
    let ss: Vec<_> = (0..=MAX_INDEX_STREAMS as i64 / 2)
        .map(|k| raw(10 * k, &[0], None))
        .collect();
    let mut data = vec![0; 10 * ss.len()];
    data[..10].copy_from_slice(&ident(0, &[]));
    let link = cat(&[&data, &index41(data.len() as i64, &ss, &[])]);
    let mut ix = Index::default();
    ix.load_stream(&mut Cursor::new(link.repeat(2))).unwrap();
    assert_eq!(ix.streams().len(), 2 * ss.len());
    let mut b = Vec::new();
    let res = ix.append_to(&mut b, ix.total_uncompressed(), ix.total_compressed());
    let loaded = res.is_ok().then(|| Index::default().load(&b).map(drop));
    assert!(res.is_err(), "append_to: {res:?}, load: {loaded:?}");
}
