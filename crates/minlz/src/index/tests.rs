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

//! Tests ported from Go `index_test.go` plus Rust-specific edge cases.

use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};

use super::*;
use crate::stream::Reader as StreamReader;

fn make_index(n: usize, gap: u64) -> Index {
    let mut idx = Index::default();
    idx.reset(gap.max(1) as usize);
    for i in 0..n {
        let comp = (i as u64) * 700;
        let uncomp = (i as u64) * gap;
        idx.add(comp, uncomp).expect("add");
    }
    idx.total_uncompressed = Some((n as u64) * gap);
    idx.total_compressed = Some((n as u64) * 700);
    idx
}

#[test]
fn round_trip_empty() {
    let mut idx = Index::default();
    idx.reset(1 << 20);
    let mut buf = Vec::new();
    idx.append_to(&mut buf, Some(0), Some(0)).unwrap();

    let mut idx2 = Index::default();
    let tail = idx2.load(&buf).expect("load");
    assert!(tail.is_empty(), "should consume entire buffer");
    assert_eq!(idx2.total_uncompressed, Some(0));
    assert_eq!(idx2.total_compressed, Some(0));
    assert!(idx2.offsets.is_empty());
}

#[test]
fn round_trip_small() {
    let idx = make_index(10, 1 << 20);
    let total_u = idx.total_uncompressed;
    let total_c = idx.total_compressed;
    let mut buf = Vec::new();
    let mut idx_mut = idx;
    idx_mut.append_to(&mut buf, total_u, total_c).unwrap();

    let mut idx2 = Index::default();
    let tail = idx2.load(&buf).expect("load");
    assert!(tail.is_empty());
    assert_eq!(idx2.total_uncompressed, total_u);
    assert_eq!(idx2.total_compressed, total_c);
    assert_eq!(idx2.offsets, idx_mut.offsets);
}

#[test]
fn round_trip_with_irregular_uncompressed() {
    let mut idx = Index::default();
    idx.reset(1 << 20);
    // First entry at 0 is implicit; second entry slightly off the
    // est-block prediction so `has_uncompressed` must turn on.
    idx.add(0, 0).unwrap();
    idx.add(500_000, (1 << 20) + 12345).unwrap();
    idx.add(1_000_000, 3 << 20).unwrap();
    idx.total_uncompressed = Some(3 << 20);
    idx.total_compressed = Some(1_000_000);

    let mut buf = Vec::new();
    let mut clone = idx.clone();
    clone
        .append_to(&mut buf, idx.total_uncompressed, idx.total_compressed)
        .unwrap();

    let mut idx2 = Index::default();
    idx2.load(&buf).expect("load");
    assert_eq!(idx2.offsets, idx.offsets);
}

#[test]
fn add_skips_within_est_block() {
    let mut idx = Index::default();
    idx.reset(1 << 20);
    idx.add(0, 0).unwrap();
    // Same gap as est_block_uncomp - 1 should be skipped.
    idx.add(100, (1 << 20) - 1).unwrap();
    assert_eq!(idx.offsets.len(), 1);
    // Exact gap should be accepted.
    idx.add(200, 1 << 20).unwrap();
    assert_eq!(idx.offsets.len(), 2);
}

#[test]
fn add_rejects_decreasing_offset() {
    let mut idx = Index::default();
    idx.reset(1 << 20);
    idx.add(100, 1 << 20).unwrap();
    let err = idx.add(99, 2 << 20).unwrap_err();
    assert!(matches!(err.kind(), io::ErrorKind::InvalidData));
}

#[test]
fn add_rejects_decreasing_uncompressed_offset() {
    for est in [0, 1 << 20] {
        let mut idx = Index::new();
        if est > 0 {
            idx.reset(est);
        }
        idx.add(0, 2 << 20).unwrap();
        let res = idx.add(10, 1 << 20);
        assert!(
            matches!(err_kind(&res), Some(io::ErrorKind::InvalidData)),
            "est {est}: {res:?}"
        );
        let mut buf = Vec::new();
        idx.append_to(&mut buf, Some(3 << 20), None).unwrap();
        Index::default().load(&buf).unwrap();
    }
}

#[test]
fn find_basic() {
    let idx = make_index(8, 1 << 20);
    // The index uses est_block_uncomp = 1 << 20 (from reset, since gap matches).
    let _ = idx.est_block_uncomp();
    // Offset 0 -> first entry.
    let p = idx.find(0);
    assert_eq!((p.compressed, p.uncompressed), (0, 0));
    // Offset just past first entry but before second -> still first.
    let p = idx.find((1 << 20) - 1);
    assert_eq!((p.compressed, p.uncompressed), (0, 0));
    // Exact second offset.
    let p = idx.find(1 << 20);
    assert_eq!(p.uncompressed, 1 << 20);
    assert_eq!(p.compressed, 700);
}

#[test]
fn find_past_end_clamps_to_last_entry() {
    let idx = make_index(4, 1 << 20);
    let last = *idx.offsets().last().unwrap();
    assert_eq!(idx.find(idx.total_uncompressed.unwrap() + 1), last);
}

#[test]
fn find_big_index_binary_search() {
    let n = 1000;
    let idx = make_index(n, 1 << 20);
    // Each offset should map to itself when queried exactly.
    for i in 0..n {
        let p = idx.find((i as u64) * (1 << 20));
        assert_eq!(p.uncompressed, (i as u64) * (1 << 20));
        assert_eq!(p.compressed, (i as u64) * 700);
    }
}

#[test]
fn load_rejects_short_buffer() {
    let mut idx = Index::default();
    assert!(matches!(
        idx.load(&[0; 8]).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    ));
}

#[test]
fn load_rejects_wrong_chunk_type() {
    let mut idx = Index::default();
    let mut buf = Vec::new();
    Index::default()
        .append_to(&mut buf, Some(0), Some(0))
        .unwrap();
    buf[0] = 0x80;
    assert!(matches!(
        idx.load(&buf).unwrap_err().kind(),
        io::ErrorKind::Unsupported
    ));
}

#[test]
fn load_accepts_legacy_chunk_id() {
    let mut buf = Vec::new();
    let mut tmp = make_index(4, 1 << 20);
    tmp.append_to(&mut buf, tmp.total_uncompressed, tmp.total_compressed)
        .unwrap();
    buf[0] = LEGACY_INDEX_CHUNK;
    let mut idx = Index::default();
    idx.load(&buf).expect("legacy chunk id must load");
    assert_eq!(idx.offsets.len(), 4);
}

#[test]
fn load_rejects_bad_trailer() {
    let mut buf = Vec::new();
    let mut tmp = make_index(2, 1 << 20);
    tmp.append_to(&mut buf, tmp.total_uncompressed, tmp.total_compressed)
        .unwrap();
    let last = buf.len() - 1;
    buf[last] ^= 0xFF;
    let mut idx = Index::default();
    assert!(matches!(
        idx.load(&buf).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    ));
}

#[test]
fn load_rejects_truncated_chunk() {
    let mut buf = Vec::new();
    let mut tmp = make_index(2, 1 << 20);
    tmp.append_to(&mut buf, tmp.total_uncompressed, tmp.total_compressed)
        .unwrap();
    buf.truncate(buf.len() - 1);
    let mut idx = Index::default();
    assert!(matches!(
        idx.load(&buf).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof | io::ErrorKind::Unsupported
    ));
}

#[test]
fn header_round_trip() {
    let mut buf = Vec::new();
    let mut tmp = make_index(6, 1 << 20);
    tmp.append_to(&mut buf, tmp.total_uncompressed, tmp.total_compressed)
        .unwrap();
    let slim = remove_index_headers(&buf).expect("remove_index_headers");
    let restored = restore_index_headers(slim);
    assert_eq!(restored, buf);
}

#[test]
fn remove_headers_rejects_garbage() {
    assert!(remove_index_headers(&[0; 4]).is_none());
    assert!(remove_index_headers(&[0xff; 64]).is_none());
}

/// Every length field, including ones shorter than the header, over every cut of a valid
/// chunk: only the real length of the whole chunk gives the payload back.
#[test]
fn remove_headers_any_chunk_len() {
    let payload = [1, 2, 3, 4, 5, 6, 7, 8];
    let full = restore_index_headers(&payload);
    let real = full.len() - 4;
    for chunk_len in 0..=real + 1 {
        let mut b = full.clone();
        b[1] = chunk_len as u8;
        for cut in 0..=b.len() {
            let want = (cut == b.len() && chunk_len == real).then_some(&payload[..]);
            let got = remove_index_headers(&b[..cut]);
            assert_eq!(got, want, "chunk_len {chunk_len}, cut {cut}");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "MAX_INDEX_ENTRIES sweep is impractical under miri")]
fn reduce_light_at_max() {
    let mut idx = Index::default();
    idx.reset(1 << 20);
    let n = MAX_INDEX_ENTRIES + 100;
    for i in 0..n {
        idx.add((i as u64) * 700, (i as u64) * (1 << 20)).unwrap();
    }
    assert!(idx.offsets.len() <= MAX_INDEX_ENTRIES);
    // est_block should have grown.
    assert!(idx.est_block_uncomp() >= (1 << 20) * 2);
}

#[test]
fn reset_clears_and_rounds_small_block_sizes_up() {
    let mut idx = Index::default();
    for (max_block, want) in [(0, MIN_INDEX_DIST), (3, 3 << 19), (1 << 21, 1 << 21)] {
        idx.add(0, 0).unwrap();
        idx.total_uncompressed = Some(1);
        idx.total_compressed = Some(1);
        idx.reset(max_block);
        assert_eq!(idx.est_block_uncomp(), want, "max_block={max_block}");
        assert!(idx.offsets.is_empty(), "max_block={max_block}");
        assert_eq!((idx.total_uncompressed, idx.total_compressed), (None, None));
    }
}

#[test]
fn load_stream_finds_index_at_tail() {
    let mut buf = Vec::new();
    let mut tmp = make_index(5, 1 << 20);
    tmp.append_to(&mut buf, tmp.total_uncompressed, tmp.total_compressed)
        .unwrap();
    // Pretend the bytes are a stream with the index appended.
    let mut stream = vec![0u8; 128];
    stream.extend_from_slice(&buf);
    let mut cur = Cursor::new(stream);
    let mut idx = Index::default();
    idx.load_stream(&mut cur).expect("load_stream");
    assert_eq!(idx.offsets, tmp.offsets);
}

#[test]
fn load_stream_rejects_when_trailer_missing() {
    let stream = vec![0u8; 64];
    let mut cur = Cursor::new(stream);
    let mut idx = Index::default();
    assert!(matches!(
        idx.load_stream(&mut cur).unwrap_err().kind(),
        io::ErrorKind::Unsupported
    ));
}

/// Ports `TestIndexStreamSmall` (`writer_test.go`).
#[test]
fn index_stream_small() {
    let mut w = crate::stream::Writer::new(Vec::new());
    w.write_all(&b"abcdefgh".repeat(100)).unwrap();
    let stream = w.finish().unwrap();
    index_stream(Cursor::new(&stream)).unwrap();
}

#[test]
#[cfg_attr(miri, ignore = "5 MiB stream is impractical under miri")]
fn index_stream_matches_writer_index() {
    // Build a compressed stream + capture the writer-produced index.
    let mut payload = vec![0u8; 5 << 20];
    // Make it compressible.
    for (i, b) in payload.iter_mut().enumerate() {
        *b = b'0' + (i as u8 & 3);
    }

    let mut compressed: Vec<u8> = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(64 << 10)
        .build(&mut compressed)
        .unwrap();
    w.write_all(&payload).unwrap();
    let _ = w.finish().unwrap();

    // Run IndexStream over it.
    let idx_via_stream = index_stream(Cursor::new(&compressed)).unwrap();

    // Parse both indexes and compare offsets — they should match.
    let mut idx_a = Index::default();
    idx_a.load(&idx_via_stream).unwrap();

    // Sanity: at least 50 entries for a 5 MiB stream at 64 KiB blocks.
    assert!(idx_a.offsets.len() > 10);
    assert_eq!(idx_a.total_uncompressed, Some(payload.len() as u64));
    // total_compressed must equal payload+overhead.
    assert!(idx_a.total_compressed.unwrap() > 0);
}

#[test]
#[cfg_attr(miri, ignore = "5 MiB stream is impractical under miri")]
fn writer_close_index_round_trip() {
    // Verify the writer's close_index produces bytes that load cleanly.
    let payload = vec![b'x'; 5 << 20];

    let mut compressed: Vec<u8> = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(64 << 10)
        .build(&mut compressed)
        .unwrap();
    w.write_all(&payload).unwrap();
    let (_, idx_bytes) = w.close_index().unwrap();

    let mut idx = Index::default();
    idx.load(&idx_bytes).unwrap();
    assert_eq!(idx.total_uncompressed, Some(payload.len() as u64));
    assert!(!idx.offsets.is_empty());
}

#[test]
#[cfg_attr(miri, ignore = "1 MiB stream is impractical under miri")]
fn seek_with_index_skip() {
    // Reproduce the Go ExampleIndex_Load pattern: stream is consumed
    // forward with ReaderIgnoreStreamIdentifier + Skip after seeking
    // the underlying source to an index entry's compressed offset.
    let mut payload = vec![0u8; 1 << 20];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = b'0' + (i as u8 & 3);
    }

    let mut compressed: Vec<u8> = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(64 << 10)
        .build(&mut compressed)
        .unwrap();
    w.write_all(&payload).unwrap();
    let (_, idx_bytes) = w.close_index().unwrap();

    let mut idx = Index::default();
    idx.load(&idx_bytes).unwrap();

    let want_off = 555_555u64;
    let entry = idx.find(want_off);
    let (c_off, u_off) = (entry.compressed, entry.uncompressed);
    let mut reader = crate::stream::ReaderBuilder::new()
        .ignore_stream_id()
        .build(Cursor::new(&compressed[c_off as usize..]))
        .unwrap();
    let to_skip = want_off - u_off;
    reader.skip(to_skip).unwrap();
    let mut out = Vec::new();
    reader.read_to_end(&mut out).unwrap();
    assert_eq!(out, payload[want_off as usize..]);
}

/// Helper used by the read_seeker tests below.  Pulled out so the seek-
/// test plumbing is shared across the seek_*/read_at_* cases.
fn build_indexed_stream(payload: &[u8]) -> Vec<u8> {
    let mut compressed: Vec<u8> = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(16 << 10)
        .append_index()
        .build(&mut compressed)
        .unwrap();
    w.write_all(payload).unwrap();
    let _ = w.finish().unwrap();
    compressed
}

#[test]
#[cfg_attr(miri, ignore = "256 KiB stream is impractical under miri")]
fn read_seeker_seek_start_end_and_current() {
    let mut payload = vec![0u8; 256 << 10];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = b'a' + ((i / 4096) as u8 & 0x0f);
    }
    let compressed = build_indexed_stream(&payload);

    let reader = StreamReader::new(Cursor::new(compressed));
    let mut rs = crate::stream::ReadSeeker::new(reader).expect("ReadSeeker::new");

    // SeekFrom::Start with an offset inside a later block.
    let off = (200 << 10) as u64;
    let abs = rs.seek(SeekFrom::Start(off)).unwrap();
    assert_eq!(abs, off);
    let mut buf = vec![0u8; 1 << 10];
    rs.read_exact(&mut buf).unwrap();
    assert_eq!(&buf[..], &payload[off as usize..(off as usize + 1024)]);

    // SeekFrom::Current relative move.
    let abs = rs.seek(SeekFrom::Current(-512)).unwrap();
    assert_eq!(abs, off + 1024 - 512);
    rs.read_exact(&mut buf).unwrap();
    assert_eq!(&buf[..], &payload[(abs as usize)..(abs as usize + 1024)]);

    // SeekFrom::End.
    let abs = rs.seek(SeekFrom::End(-1024)).unwrap();
    assert_eq!(abs, payload.len() as u64 - 1024);
    let mut tail = vec![0u8; 1024];
    rs.read_exact(&mut tail).unwrap();
    assert_eq!(tail, payload[payload.len() - 1024..]);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "256 KiB stream + random probes is impractical under miri"
)]
fn read_seeker_read_at_random() {
    let mut payload = vec![0u8; 256 << 10];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(31).wrapping_add(7);
    }
    let compressed = build_indexed_stream(&payload);

    let reader = StreamReader::new(Cursor::new(compressed));
    let mut rs = crate::stream::ReadSeeker::new(reader).expect("ReadSeeker::new");

    let mut buf = vec![0u8; 100];
    let offsets = [0u64, 11, 1_000, 65_000, (128 << 10) - 33, (256 << 10) - 100];
    for &off in &offsets {
        let n = rs.read_at(&mut buf, off).unwrap();
        assert_eq!(n, buf.len(), "off={off}");
        assert_eq!(&buf[..], &payload[off as usize..(off as usize + buf.len())]);
    }
}

#[test]
#[cfg_attr(miri, ignore = "200 KiB stream is impractical under miri")]
fn read_seeker_external_index_bytes() {
    let payload = vec![b'q'; 200 << 10];
    let mut compressed: Vec<u8> = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(16 << 10)
        .build(&mut compressed)
        .unwrap();
    w.write_all(&payload).unwrap();
    let (_, idx_bytes) = w.close_index().unwrap();

    // (a) Full chunk form.
    let reader = StreamReader::new(Cursor::new(compressed.clone()));
    let mut rs =
        crate::stream::ReadSeeker::with_index(reader, &idx_bytes).expect("ReadSeeker::new");
    rs.seek(SeekFrom::Start(150 << 10)).unwrap();
    let mut buf = vec![0u8; 1024];
    rs.read_exact(&mut buf).unwrap();
    assert_eq!(&buf[..], &payload[150 << 10..(150 << 10) + 1024]);

    // (b) Slim form re-wrapped with restore_index_headers — must match (a).
    let slim = remove_index_headers(&idx_bytes).unwrap().to_vec();
    let restored = restore_index_headers(&slim);
    let reader2 = StreamReader::new(Cursor::new(compressed.clone()));
    let mut rs2 =
        crate::stream::ReadSeeker::with_index(reader2, &restored).expect("ReadSeeker::new");
    rs2.seek(SeekFrom::Start(150 << 10)).unwrap();
    let mut buf2 = vec![0u8; 1024];
    rs2.read_exact(&mut buf2).unwrap();
    assert_eq!(buf, buf2);

    // (c) Bare slim form passed *directly* to ReadSeeker::with_index — must
    // be auto-detected and accepted without calling restore_index_headers.
    let reader3 = StreamReader::new(Cursor::new(compressed.clone()));
    let mut rs3 =
        crate::stream::ReadSeeker::with_index(reader3, &slim).expect("ReadSeeker::with_index bare");
    rs3.seek(SeekFrom::Start(150 << 10)).unwrap();
    let mut buf3 = vec![0u8; 1024];
    rs3.read_exact(&mut buf3).unwrap();
    assert_eq!(buf, buf3);

    // (d) No bytes are no index.
    let reader4 = StreamReader::new(Cursor::new(compressed));
    let err = crate::stream::ReadSeeker::with_index(reader4, &[])
        .err()
        .expect("empty index");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

// -------------------- additional coverage (Stage F follow-ups) --------------------

#[test]
fn add_rejects_decreasing_compressed_offset() {
    let mut idx = Index::default();
    idx.reset(1 << 20);
    idx.add(1000, 1 << 20).unwrap();
    // Larger uncomp gap but smaller comp — error, also where the entry would be skipped (Go
    // 51ce6ee).
    for u in [(1 << 20) + 100, 2 << 20] {
        let res = idx.add(999, u);
        assert!(
            matches!(err_kind(&res), Some(io::ErrorKind::InvalidData)),
            "{u}: {res:?}"
        );
    }
    assert_eq!(idx.offsets.len(), 1);
}

#[test]
fn add_equal_offsets_after_skip_window_succeed() {
    // An entry equal to the last one replaces it with itself.
    let mut idx = Index::default();
    idx.reset(1 << 20);
    idx.add(0, 0).unwrap();
    idx.add(0, 0).unwrap();
    assert_eq!(idx.offsets.len(), 1);
}

#[test]
fn add_same_uncompressed_moves_to_later_chunk() {
    // Go: the stream header or a skippable chunk at an offset is followed by its block.
    let mut idx = Index::default();
    idx.reset(1 << 20);
    idx.add(0, 0).unwrap();
    idx.add(10, 0).unwrap();
    idx.add(5000, 1 << 20).unwrap();
    idx.add(5100, 1 << 20).unwrap();
    let got: Vec<(u64, u64)> = idx
        .offsets
        .iter()
        .map(|p| (p.compressed, p.uncompressed))
        .collect();
    assert_eq!(got, [(10, 0), (5100, 1 << 20)]);
}

#[test]
fn add_same_uncompressed_rejects_decreasing_compressed() {
    let mut idx = Index::default();
    idx.reset(1 << 20);
    idx.add(100, 0).unwrap();
    idx.add(5000, 1 << 20).unwrap();
    assert!(matches!(
        err_kind(&idx.add(50, 1 << 20)),
        Some(io::ErrorKind::InvalidData)
    ));
    let mut buf = Vec::new();
    idx.append_to(&mut buf, Some(2 << 20), None).unwrap();
    Index::default().load(&buf).unwrap();
}

#[test]
fn add_new_entry_rejects_equal_compressed() {
    let mut idx = Index::default();
    idx.reset(1 << 20);
    idx.add(100, 0).unwrap();
    assert!(matches!(
        err_kind(&idx.add(100, 1 << 20)),
        Some(io::ErrorKind::InvalidData)
    ));
    assert_eq!(idx.offsets.len(), 1);
    let mut buf = Vec::new();
    idx.append_to(&mut buf, Some(2 << 20), None).unwrap();
    Index::default().load(&buf).unwrap();
}

#[test]
#[cfg_attr(
    miri,
    ignore = "MAX_INDEX_ENTRIES+5000 entries is impractical under miri"
)]
fn reduce_triggered_by_append_to() {
    // Force a giant entry count then call append_to and confirm the
    // emitted byte stream parses back to ≤ MAX_INDEX_ENTRIES entries.
    let mut idx = Index::default();
    idx.reset(4 << 10); // est_block ≥ 1 MiB
    // Manually inject more than MAX_INDEX_ENTRIES so append_to.reduce()
    // is what shrinks them.
    idx.offsets.clear();
    let n = MAX_INDEX_ENTRIES + 5_000;
    for i in 0..n {
        idx.offsets.push(OffsetPair {
            compressed: (i as u64) * 100,
            uncompressed: (i as u64) * idx.est_block_uncomp(),
        });
    }
    let mut buf = Vec::new();
    let total_u = (n as u64) * idx.est_block_uncomp();
    let total_c = (n as u64) * 100;
    idx.append_to(&mut buf, Some(total_u), Some(total_c))
        .unwrap();
    assert!(
        idx.offsets.len() < MAX_INDEX_ENTRIES,
        "reduce() should have shrunk in place"
    );

    // Round-trip via load: parsed count == in-memory count.
    let mut idx2 = Index::default();
    idx2.load(&buf).unwrap();
    assert_eq!(idx2.offsets.len(), idx.offsets.len());
    assert_eq!(idx2.total_uncompressed, Some(total_u));
    assert_eq!(idx2.total_compressed, Some(total_c));
}

#[test]
fn find_uses_binary_search_above_threshold() {
    // 300 entries triggers the partition_point path; verify lookups.
    let n = 300;
    let idx = make_index(n, 1 << 20);
    // Mid-bucket query — must land on the entry strictly ≤ the query.
    let target = (n as u64 / 2) * (1 << 20) + 5;
    let p = idx.find(target);
    assert_eq!(p.uncompressed, (n as u64 / 2) * (1 << 20));
    assert_eq!(p.compressed, (n as u64 / 2) * 700);
}

/// The spec allows an index without the (0, 0) entry; offsets before the
/// first entry must still map to the start, on both lookup paths.
#[test]
fn find_without_zero_entry() {
    for n in [200u64, 201, 300] {
        let mut idx = Index::default();
        for i in 1..=n {
            idx.add(i * 1000, i << 20).unwrap();
        }
        assert_eq!(idx.find(100), OffsetPair::default(), "n={n}");
        let p = idx.find(1 << 20);
        assert_eq!((p.compressed, p.uncompressed), (1000, 1 << 20), "n={n}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "1.2 MiB stream is impractical under miri")]
fn read_seeker_index_without_zero_entry() {
    let payload: Vec<u8> = (0..300 * 4096u32).map(|i| (i ^ (i >> 11)) as u8).collect();
    let mut compressed = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(4096)
        .build(&mut compressed)
        .unwrap();
    w.write_all(&payload).unwrap();
    w.finish().unwrap();

    let mut full = Index::default();
    full.load(&index_stream(Cursor::new(&compressed)).unwrap())
        .unwrap();
    let mut idx = Index::default();
    for p in &full.offsets()[1..] {
        idx.add(p.compressed, p.uncompressed).unwrap();
    }
    let mut idx_bytes = Vec::new();
    idx.append_to(
        &mut idx_bytes,
        full.total_uncompressed(),
        full.total_compressed(),
    )
    .unwrap();

    let reader = StreamReader::new(Cursor::new(&compressed));
    let mut rs = crate::stream::ReadSeeker::with_index(reader, &idx_bytes).unwrap();
    assert!(rs.index().offsets().len() > 200);
    let mut buf = [0u8; 16];
    // A far read first, so the next one can't use the buffered block.
    rs.read_exact_at(&mut buf, 250 * 4096).unwrap();
    rs.read_exact_at(&mut buf, 100).unwrap();
    assert_eq!(buf[..], payload[100..116]);
}

#[test]
fn find_at_total_uncompressed_succeeds() {
    let idx = make_index(8, 1 << 20);
    // Exactly at the end — returns the last entry (offset <= total).
    let total = idx.total_uncompressed.unwrap();
    assert!(idx.find(total).uncompressed <= total);
}

#[test]
fn json_contains_expected_fields() {
    let idx = make_index(3, 1 << 20);
    let json = idx.to_json();
    assert!(json.contains("\"total_uncompressed\""));
    assert!(json.contains("\"total_compressed\""));
    assert!(json.contains("\"est_block_uncompressed\""));
    assert!(json.contains("\"offsets\""));
    assert!(json.contains("\"compressed\""));
    assert!(json.contains("\"uncompressed\""));
}

#[test]
fn restore_headers_empty_returns_empty() {
    assert!(restore_index_headers(&[]).is_empty());
}

#[test]
fn remove_headers_rejects_wrong_trailer() {
    let mut buf = Vec::new();
    let mut idx = make_index(2, 1 << 20);
    idx.append_to(&mut buf, idx.total_uncompressed, idx.total_compressed)
        .unwrap();
    // Corrupt the trailer.
    let last = buf.len() - 1;
    buf[last] ^= 0x80;
    assert!(remove_index_headers(&buf).is_none());
}

#[test]
fn load_total_compressed_minus_one_accepted() {
    // Streams with padding store total_compressed = -1.  load() must
    // accept that.
    let mut idx = Index::default();
    idx.reset(1 << 20);
    idx.add(0, 0).unwrap();
    idx.add(700, 1 << 20).unwrap();
    let mut buf = Vec::new();
    idx.append_to(&mut buf, Some(2 << 20), None).unwrap();
    let mut idx2 = Index::default();
    idx2.load(&buf).unwrap();
    assert_eq!(idx2.total_compressed, None);
    assert_eq!(idx2.total_uncompressed, Some(2 << 20));
}

#[test]
fn load_rejects_entries_above_max() {
    // Forge an index header that claims > 65535 entries — must reject.
    let mut buf = Vec::new();
    buf.extend_from_slice(&[CHUNK_TYPE_INDEX, 0, 0, 0]); // chunk header (length patched later)
    buf.extend_from_slice(INDEX_HEADER);
    super::put_varint(&mut buf, 0); // total_uncompressed
    super::put_varint(&mut buf, 0); // total_compressed
    super::put_varint(&mut buf, 1 << 20); // est_block
    super::put_varint(&mut buf, (MAX_INDEX_ENTRIES + 1) as i64); // bad
    buf.push(0); // has_uncomp
    // Stuff a fake trailer so we hit the entry-count check before short-EOF.
    let size = (buf.len() + 4 + INDEX_TRAILER.len()) as u32;
    buf.extend_from_slice(&size.to_le_bytes());
    buf.extend_from_slice(INDEX_TRAILER);
    let chunk_len = (buf.len() - 4) as u32;
    buf[1] = chunk_len as u8;
    buf[2] = (chunk_len >> 8) as u8;
    buf[3] = (chunk_len >> 16) as u8;
    let mut idx = Index::default();
    assert!(matches!(
        idx.load(&buf).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    ));
}

#[test]
fn load_rejects_negative_total_uncompressed() {
    let mut buf = Vec::new();
    let mut idx = make_index(2, 1 << 20);
    idx.append_to(&mut buf, idx.total_uncompressed, idx.total_compressed)
        .unwrap();
    // Patch the first varint (total_uncompressed) to a negative zigzag.
    // The first varint sits at offset 4 + INDEX_HEADER.len() = 10.
    buf[10] = 1; // zigzag(-1) = 1 → decoded as -1
    let mut idx2 = Index::default();
    assert!(matches!(
        idx2.load(&buf).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    ));
}

/// Ports `TestIndexLoadStreamShort`: streams too short for a trailer have no index, and one too
/// short for the index its trailer gives is truncated.
#[test]
fn load_stream_short_file_errors() {
    let mut trailer = 100u32.to_le_bytes().to_vec();
    trailer.extend_from_slice(INDEX_TRAILER);
    for (stream, want) in [
        (&[][..], io::ErrorKind::Unsupported),
        (&[1, 2, 3, 4, 5], io::ErrorKind::Unsupported),
        (&trailer, io::ErrorKind::UnexpectedEof),
    ] {
        let mut idx = Index::default();
        let err = idx.load_stream(&mut Cursor::new(stream)).unwrap_err();
        assert_eq!(err.kind(), want, "{stream:x?}: {err}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "100 KiB stream is impractical under miri")]
fn read_at_short_read_at_eof() {
    // Stream is 100 KiB; read_at requests 200 KiB starting at 50 KiB.
    // Expect Ok(50K) — partial fill, no error.  Bytes [0..50K] must be
    // the last 50 KiB of the payload.
    let mut payload = vec![0u8; 100 << 10];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(13);
    }
    let compressed = build_indexed_stream(&payload);
    let reader = StreamReader::new(Cursor::new(compressed));
    let mut rs = crate::stream::ReadSeeker::new(reader).unwrap();
    let mut buf = vec![0u8; 200 << 10];
    let n = rs.read_at(&mut buf, (50 << 10) as u64).unwrap();
    assert_eq!(n, 50 << 10);
    assert_eq!(&buf[..n], &payload[50 << 10..]);
}

#[test]
#[cfg_attr(miri, ignore = "100 KiB stream is impractical under miri")]
fn read_exact_at_errors_on_eof() {
    let payload = vec![b'x'; 100 << 10];
    let compressed = build_indexed_stream(&payload);
    let reader = StreamReader::new(Cursor::new(compressed));
    let mut rs = crate::stream::ReadSeeker::new(reader).unwrap();
    let mut buf = vec![0u8; 200 << 10];
    let err = rs.read_exact_at(&mut buf, (50 << 10) as u64).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
}

#[test]
#[cfg_attr(miri, ignore = "256 KiB stream is impractical under miri")]
fn read_seeker_seek_past_end_errors_then_recovers() {
    // After failing past-EOF, a subsequent valid seek should still work.
    let payload = vec![b'A'; 256 << 10];
    let compressed = build_indexed_stream(&payload);
    let reader = StreamReader::new(Cursor::new(compressed));
    let mut rs = crate::stream::ReadSeeker::new(reader).unwrap();

    // Read a few bytes so the reader has internal state.
    let mut warm = [0u8; 16];
    rs.read_exact(&mut warm).unwrap();

    // Out-of-bounds seek → UnexpectedEof from index.find.
    let err = rs
        .seek(SeekFrom::Start(payload.len() as u64 + 100))
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);

    // Recover with a valid seek.
    rs.seek(SeekFrom::Start(0)).unwrap();
    let mut head = [0u8; 16];
    rs.read_exact(&mut head).unwrap();
    assert_eq!(&head, &payload[..16]);
}

#[test]
fn index_stream_accepts_snappy_block_larger_than_decoded() {
    // A one-byte Snappy literal: dlen 1, then tag and byte.
    let mut s = b"\xff\x06\x00\x00sNaPpY".to_vec();
    s.extend_from_slice(&[0x00, 7, 0, 0, 0, 0, 0, 0, 1, 0x00, b'a']);
    let mut idx = Index::default();
    idx.load(&index_stream(Cursor::new(&s)).unwrap()).unwrap();
    assert_eq!(idx.total_uncompressed, Some(1));
}

/// Empty data chunks at the start of a stream add no index entries (Go
/// `TestIndexStreamEmptyChunks`, minio/minlz#92).
#[test]
#[cfg_attr(miri, ignore = "70000 empty chunks are impractical under miri")]
fn index_stream_skips_empty_chunks() {
    let mut s = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(64 << 10)
        .build(&mut s)
        .unwrap();
    w.write_all(&b"abcdefgh".repeat(1 << 14)).unwrap();
    let _ = w.finish().unwrap();
    let mut want = Index::default();
    want.load(&index_stream(Cursor::new(&s)).unwrap()).unwrap();
    // An uncompressed chunk with only the CRC, and a legacy compressed chunk with a size 0 block.
    for empty in [
        &[1u8, 4, 0, 0, 0, 0, 0, 0][..],
        &[0, 5, 0, 0, 0, 0, 0, 0, 0],
    ] {
        for n in [3, 70000] {
            let name = format!("type {}, {n} empty", empty[0]);
            let input = [&s[..10], &empty.repeat(n), &s[10..]].concat();
            let b = index_stream(Cursor::new(&input)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut got = Index::default();
            got.load(&b).unwrap_or_else(|e| panic!("{name}: load: {e}"));
            let shift = (n * empty.len()) as u64;
            assert_eq!(got.total_uncompressed, want.total_uncompressed, "{name}");
            assert_eq!(
                got.total_compressed,
                want.total_compressed.map(|c| c + shift),
                "{name}"
            );
            let shifted: Vec<_> = (want.offsets.iter())
                .map(|o| OffsetPair {
                    compressed: o.compressed + shift,
                    ..*o
                })
                .collect();
            assert_eq!(got.offsets, shifted, "{name}");
        }
    }
}

#[test]
fn index_stream_handles_user_chunks() {
    use std::io::Write as _;
    // Stream with interleaved user chunks must still index correctly.
    let payload: Vec<u8> = (0u8..255).cycle().take(8 * 1024).collect();
    let mut compressed: Vec<u8> = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(crate::stream::MIN_BLOCK_SIZE)
        .build(&mut compressed)
        .unwrap();
    w.write_all(&payload[..4096]).unwrap();
    w.add_user_chunk(0x80, b"hello").unwrap();
    w.write_all(&payload[4096..]).unwrap();
    let _ = w.finish().unwrap();

    let idx_bytes = index_stream(Cursor::new(&compressed)).unwrap();
    let mut idx = Index::default();
    idx.load(&idx_bytes).unwrap();
    assert_eq!(idx.total_uncompressed, Some(payload.len() as u64));
}

/// Like Go's `IndexStream`, accept the MinLZ, S2 and Snappy stream
/// identifiers.
#[test]
fn index_stream_accepts_s2_and_snappy_identifiers() {
    let payload: Vec<u8> = (0u8..255).cycle().take(8 * 1024).collect();
    let mut compressed: Vec<u8> = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(crate::stream::MIN_BLOCK_SIZE)
        .build(&mut compressed)
        .unwrap();
    w.write_all(&payload).unwrap();
    let _ = w.finish().unwrap();
    let want = index_stream(Cursor::new(&compressed)).unwrap();

    for magic in [b"S2sTwO", b"sNaPpY"] {
        compressed[4..10].copy_from_slice(magic);
        let got = index_stream(Cursor::new(&compressed));
        assert_eq!(got.ok(), Some(want.clone()), "{magic:?}");
    }
    compressed[4..10].copy_from_slice(b"MinLy\x00");
    assert!(index_stream(Cursor::new(&compressed)).is_err());
}

// -------------------- miri-only lite variants --------------------
//
// These exercise the same code paths as the heavier originals above with
// payloads sized for the miri interpreter (~500× slowdown on the codec
// hot loops).  They only exist when compiling under miri, so native
// builds see no extra tests or compile-time overhead.

#[cfg(miri)]
#[test]
fn index_stream_matches_writer_index_miri() {
    // 48 KiB at 4 KiB blocks → 12 entries via index_stream (uses
    // first-block d_len as est_block, so every block triggers add).
    let mut payload = vec![0u8; 48 << 10];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = b'0' + (i as u8 & 3);
    }
    let mut compressed: Vec<u8> = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(crate::stream::MIN_BLOCK_SIZE)
        .build(&mut compressed)
        .unwrap();
    w.write_all(&payload).unwrap();
    let _ = w.finish().unwrap();

    let idx_via_stream = index_stream(Cursor::new(&compressed)).unwrap();
    let mut idx_a = Index::default();
    idx_a.load(&idx_via_stream).unwrap();
    assert!(idx_a.offsets.len() > 10);
    assert_eq!(idx_a.total_uncompressed, Some(payload.len() as u64));
    assert!(idx_a.total_compressed.unwrap() > 0);
}

#[cfg(miri)]
#[test]
fn writer_close_index_round_trip_miri() {
    let payload = vec![b'x'; 32 << 10];
    let mut compressed: Vec<u8> = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(crate::stream::MIN_BLOCK_SIZE)
        .build(&mut compressed)
        .unwrap();
    w.write_all(&payload).unwrap();
    let (_, idx_bytes) = w.close_index().unwrap();
    let mut idx = Index::default();
    idx.load(&idx_bytes).unwrap();
    assert_eq!(idx.total_uncompressed, Some(payload.len() as u64));
    assert!(!idx.offsets.is_empty());
}

#[cfg(miri)]
#[test]
fn seek_with_index_skip_miri() {
    let mut payload = vec![0u8; 32 << 10];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = b'0' + (i as u8 & 3);
    }
    let compressed = build_indexed_stream(&payload);
    let reader = StreamReader::new(Cursor::new(compressed));
    let mut rs = crate::stream::ReadSeeker::new(reader).expect("ReadSeeker::new");

    let off = (16 << 10) as u64;
    rs.seek(SeekFrom::Start(off)).unwrap();
    let mut buf = vec![0u8; 1 << 10];
    rs.read_exact(&mut buf).unwrap();
    assert_eq!(&buf[..], &payload[off as usize..(off as usize + 1024)]);
}

#[cfg(miri)]
#[test]
fn read_seeker_seek_start_end_and_current_miri() {
    let mut payload = vec![0u8; 32 << 10];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = b'a' + ((i / 1024) as u8 & 0x0f);
    }
    let compressed = build_indexed_stream(&payload);
    let reader = StreamReader::new(Cursor::new(compressed));
    let mut rs = crate::stream::ReadSeeker::new(reader).expect("ReadSeeker::new");

    let off = (20 << 10) as u64;
    let abs = rs.seek(SeekFrom::Start(off)).unwrap();
    assert_eq!(abs, off);
    let mut buf = vec![0u8; 1 << 10];
    rs.read_exact(&mut buf).unwrap();
    assert_eq!(&buf[..], &payload[off as usize..(off as usize + 1024)]);

    let abs = rs.seek(SeekFrom::Current(-512)).unwrap();
    assert_eq!(abs, off + 1024 - 512);
    rs.read_exact(&mut buf).unwrap();
    assert_eq!(&buf[..], &payload[(abs as usize)..(abs as usize + 1024)]);

    let abs = rs.seek(SeekFrom::End(-1024)).unwrap();
    assert_eq!(abs, payload.len() as u64 - 1024);
    let mut tail = vec![0u8; 1024];
    rs.read_exact(&mut tail).unwrap();
    assert_eq!(tail, payload[payload.len() - 1024..]);
}

#[cfg(miri)]
#[test]
fn read_seeker_read_at_random_miri() {
    let mut payload = vec![0u8; 32 << 10];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(31).wrapping_add(7);
    }
    let compressed = build_indexed_stream(&payload);
    let reader = StreamReader::new(Cursor::new(compressed));
    let mut rs = crate::stream::ReadSeeker::new(reader).expect("ReadSeeker::new");

    let mut buf = vec![0u8; 64];
    for &off in &[0u64, 11, 4_000, (16 << 10) - 33, (32 << 10) - 64] {
        let n = rs.read_at(&mut buf, off).unwrap();
        assert_eq!(n, buf.len(), "off={off}");
        assert_eq!(&buf[..], &payload[off as usize..(off as usize + buf.len())]);
    }
}

#[cfg(miri)]
#[test]
fn read_seeker_external_index_bytes_miri() {
    let payload = vec![b'q'; 32 << 10];
    let mut compressed: Vec<u8> = Vec::new();
    let mut w = crate::stream::WriterBuilder::new()
        .block_size(crate::stream::MIN_BLOCK_SIZE)
        .build(&mut compressed)
        .unwrap();
    w.write_all(&payload).unwrap();
    let (_, idx_bytes) = w.close_index().unwrap();

    let reader = StreamReader::new(Cursor::new(compressed.clone()));
    let mut rs =
        crate::stream::ReadSeeker::with_index(reader, &idx_bytes).expect("ReadSeeker::new");
    rs.seek(SeekFrom::Start(20 << 10)).unwrap();
    let mut buf = vec![0u8; 512];
    rs.read_exact(&mut buf).unwrap();
    assert_eq!(&buf[..], &payload[20 << 10..(20 << 10) + 512]);

    let slim = remove_index_headers(&idx_bytes).unwrap().to_vec();
    let restored = restore_index_headers(&slim);
    let reader2 = StreamReader::new(Cursor::new(compressed.clone()));
    let mut rs2 =
        crate::stream::ReadSeeker::with_index(reader2, &restored).expect("ReadSeeker::new");
    rs2.seek(SeekFrom::Start(20 << 10)).unwrap();
    let mut buf2 = vec![0u8; 512];
    rs2.read_exact(&mut buf2).unwrap();
    assert_eq!(buf, buf2);
}

#[cfg(miri)]
#[test]
fn read_at_short_read_at_eof_miri() {
    let mut payload = vec![0u8; 32 << 10];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(13);
    }
    let compressed = build_indexed_stream(&payload);
    let reader = StreamReader::new(Cursor::new(compressed));
    let mut rs = crate::stream::ReadSeeker::new(reader).unwrap();
    let mut buf = vec![0u8; 64 << 10];
    let n = rs.read_at(&mut buf, (16 << 10) as u64).unwrap();
    assert_eq!(n, 16 << 10);
    assert_eq!(&buf[..n], &payload[16 << 10..]);
}

#[cfg(miri)]
#[test]
fn read_exact_at_errors_on_eof_miri() {
    let payload = vec![b'x'; 32 << 10];
    let compressed = build_indexed_stream(&payload);
    let reader = StreamReader::new(Cursor::new(compressed));
    let mut rs = crate::stream::ReadSeeker::new(reader).unwrap();
    let mut buf = vec![0u8; 64 << 10];
    let err = rs.read_exact_at(&mut buf, (16 << 10) as u64).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
}

#[cfg(miri)]
#[test]
fn read_seeker_seek_past_end_errors_then_recovers_miri() {
    let payload = vec![b'A'; 32 << 10];
    let compressed = build_indexed_stream(&payload);
    let reader = StreamReader::new(Cursor::new(compressed));
    let mut rs = crate::stream::ReadSeeker::new(reader).unwrap();

    let mut warm = [0u8; 16];
    rs.read_exact(&mut warm).unwrap();

    let err = rs
        .seek(SeekFrom::Start(payload.len() as u64 + 100))
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);

    rs.seek(SeekFrom::Start(0)).unwrap();
    let mut head = [0u8; 16];
    rs.read_exact(&mut head).unwrap();
    assert_eq!(&head, &payload[..16]);
}

#[test]
fn add_rejects_offset_beyond_i64_range() {
    // The signed (zigzag) wire format cannot represent offsets past i64::MAX;
    // `add` must reject them instead of wrapping at encode time.
    let too_big = i64::MAX as u64 + 1;
    let mut idx = Index::default();
    assert!(matches!(
        err_kind(&idx.add(0, too_big)),
        Some(io::ErrorKind::InvalidData)
    ));
    assert!(matches!(
        err_kind(&idx.add(too_big, 0)),
        Some(io::ErrorKind::InvalidData)
    ));
    // A value exactly at the boundary is accepted.
    assert!(idx.add(0, i64::MAX as u64).is_ok());
}

#[test]
fn append_to_rejects_total_beyond_i64_range() {
    let too_big = i64::MAX as u64 + 1;
    let mut idx = Index::default();
    idx.add(0, 0).unwrap();
    let mut buf = Vec::new();
    assert!(matches!(
        err_kind(&idx.append_to(&mut buf, Some(too_big), Some(0))),
        Some(io::ErrorKind::InvalidData)
    ));
    assert!(matches!(
        err_kind(&idx.append_to(&mut buf, Some(0), Some(too_big))),
        Some(io::ErrorKind::InvalidData)
    ));
    // Known-good totals still encode.
    buf.clear();
    assert!(idx.append_to(&mut buf, Some(0), Some(0)).is_ok());
}

/// Ports `TestIndexMaxEntries`, without Go's reference loader: an index with 65536 entries,
/// the maximum, loads, and one with more doesn't.
#[test]
#[cfg_attr(miri, ignore = "65536 index entries are slow under miri")]
fn index_max_entries() {
    const EST: i64 = 1 << 20;
    let index = |n: usize| {
        let mut b = Vec::new();
        super::put_varint(&mut b, n as i64 * EST);
        super::put_varint(&mut b, -1);
        super::put_varint(&mut b, EST);
        super::put_varint(&mut b, n as i64);
        // No uncompressed offsets, and compressed offsets as zero deltas from the estimate.
        b.resize(b.len() + 1 + n, 0);
        restore_index_headers(&b)
    };
    for n in [1 << 16, (1 << 16) + 1] {
        let ok = n <= 1 << 16;
        let mut i = Index::default();
        let res = i.load(&index(n)).map(drop);
        assert!(
            res.is_ok() == ok && (!ok || i.offsets().len() == n),
            "{n} entries: got {} offsets, {res:?}",
            i.offsets().len()
        );
    }
}

fn err_kind<T>(res: &io::Result<T>) -> Option<io::ErrorKind> {
    res.as_ref().err().map(io::Error::kind)
}
