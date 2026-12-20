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

//! `append_decompressed` and `append_to`, ported from Go's `reader_test.go`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{self, Read, Write};

use super::super::dict_tests::{Cfg, random, records, stream_err};
use super::super::format::{
    CHECKSUM_SIZE, CHUNK_HEADER_SIZE, CHUNK_TYPE_MINLZ_COMPRESSED_DATA,
    CHUNK_TYPE_UNCOMPRESSED_DATA, read_chunk_len,
};
use super::super::mt_pool::Pooled;
use super::super::{
    Error, MIN_USER_SKIPPABLE_CHUNK, Reader, ReaderBuilder, WriterBuilder, append_decompressed,
};
use super::{DecBuf, KEEP_BUF_MAX, take};
use crate::block::Level;
use crate::dict::Dict;

thread_local! {
    /// The memory of the dictionaries of each batch of blocks that `append_decompressed`
    /// decodes on this thread (Go `appendBatchHook`).
    pub(super) static BATCHES: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

fn is_too_large(e: &io::Error) -> bool {
    matches!(stream_err(e), Some(Error::TooLarge))
}

fn encode(data: &[u8], b: WriterBuilder) -> Vec<u8> {
    let mut w = b.build(Vec::new()).unwrap();
    w.write_all(data).unwrap();
    w.finish().unwrap()
}

/// The offsets of the chunks of `s`, and its end.
fn chunk_starts(s: &[u8]) -> Vec<usize> {
    let mut v = vec![0];
    while let Some(&at) = v.last().filter(|&&at| at < s.len()) {
        v.push(at + CHUNK_HEADER_SIZE + read_chunk_len(&s[at + 1..]));
    }
    v
}

/// Ports `TestAppendDecompressed`, without the S2 streams and the check of Go's pooled state,
/// with Go's `-short` damage positions and thread counts: `append_decompressed` and `append_to`
/// fail or succeed as `read` does on valid, concatenated and damaged streams, and on an error
/// `dst` holds what `read` returned before its error.
#[test]
#[cfg_attr(miri, ignore = "decodes 1 MB streams at many damage positions")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn append_matches_read() {
    let text = records(1, 300 << 10);
    let rnd = random(1, 200 << 10);
    let mixed = [&text[..100 << 10], &rnd[..100 << 10]].concat();
    let b = || WriterBuilder::new().block_size(64 << 10);
    let mut streams = vec![
        ("empty", encode(&[], b())),
        ("stored", encode(&rnd, b().uncompressed())),
        ("balanced", encode(&mixed, b().level(Level::Balanced))),
        ("simd", encode(&text, b().level(Level::BalancedSimd))),
        (
            "fast4k",
            encode(
                &text[..50 << 10],
                b().level(Level::SuperFast).block_size(4 << 10),
            ),
        ),
        (
            "padded",
            encode(
                &text[..100 << 10],
                b().level(Level::Fastest)
                    .block_size(32 << 10)
                    .padding(1 << 10)
                    .append_index(),
            ),
        ),
    ];
    let concat = [&streams[3].1[..], &streams[0].1, &streams[1].1].concat();
    streams.push(("concat", concat));

    let builder = || ReaderBuilder::new().max_block_size(1 << 20);
    let prefix = b"prefix";
    let check = |name: &str, stream: &[u8]| {
        let mut want = prefix.to_vec();
        let read = builder().build(stream).unwrap().read_to_end(&mut want);
        for threads in [1, 3] {
            let mut got = prefix.to_vec();
            let res = append_decompressed(&mut got, stream, None, threads, builder());
            assert!(
                res.is_ok() == read.is_ok() && got == want,
                "{name}: append_decompressed({threads}): {} bytes, {res:?}; read {} bytes, \
                 {read:?}",
                got.len(),
                want.len()
            );
            // A small dst makes append_to grow it.
            let mut got = prefix.to_vec();
            let res = builder()
                .build(stream)
                .unwrap()
                .append_to(&mut got, None, threads);
            assert!(
                res.is_ok() == read.is_ok() && got == want,
                "{name}: append_to({threads}): {} bytes, {res:?}; read {} bytes, {read:?}",
                got.len(),
                want.len()
            );
        }
    };
    for (name, stream) in &streams {
        check(name, stream);
        for i in (0..stream.len()).step_by((stream.len() / 20).max(1)) {
            check(&format!("{name} cut at {i}"), &stream[..i]);
            let mut bad = stream.clone();
            bad[i] ^= 0x41;
            check(&format!("{name} damaged at {i}"), &bad);
        }
    }

    // max limits the output to the whole blocks that fit.
    let (stream, want) = (&streams[2].1, &mixed);
    let n = want.len();
    for max in [
        None,
        Some(0),
        Some(1),
        Some((64 << 10) - 1),
        Some(64 << 10),
        Some((64 << 10) + 1),
        Some(n - 1),
        Some(n),
    ] {
        let fits = max.is_none_or(|m| m >= n);
        let want_n = if fits {
            n
        } else {
            max.unwrap() / (64 << 10) * (64 << 10)
        };
        let mut got = Vec::new();
        let res = append_decompressed(&mut got, stream, max, 4, ReaderBuilder::new());
        assert!(
            res.as_ref().map_or_else(is_too_large, |()| fits) && got == want[..want_n],
            "append_decompressed max {max:?}: {} bytes, {res:?}",
            got.len()
        );
        let mut r = Reader::new(&stream[..]);
        let mut got = Vec::new();
        let res = r.append_to(&mut got, max, 4);
        assert!(
            res.as_ref().map_or_else(is_too_large, |()| fits) && got == want[..want_n],
            "append_to max {max:?}: {} bytes, {res:?}",
            got.len()
        );
        // append_to reuses its buffers after reset.
        r.reset(&streams[3].1[..]);
        let mut got = Vec::new();
        r.append_to(&mut got, None, 4).unwrap();
        assert!(got == text, "append_to after reset");
    }
}

/// Small streams that Miri runs, with the unsafe code of the append decoders: blocks of each
/// kind decode on more threads than one, and a damaged block keeps the output before it.
#[test]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn append_small() {
    let data = [records(1, 8 << 10), random(1, 4 << 10), records(2, 4 << 10)].concat();
    let b = || WriterBuilder::new().block_size(4 << 10);
    for level in [Level::Balanced, Level::BalancedSimd] {
        let stream = encode(&data, b().level(level));
        let mut bad = stream.clone();
        let c = chunk_starts(&stream);
        // The data of the second block.
        bad[c[3] - 2] ^= 1;
        for (s, want) in [(&stream, &data[..]), (&bad, &data[..4 << 10])] {
            for threads in [1, 2] {
                let mut got = b"x".to_vec();
                let res = append_decompressed(&mut got, s, None, threads, ReaderBuilder::new());
                assert!(got[1..] == *want, "{level:?}: append_decompressed: {res:?}");
                assert_eq!(res.is_ok(), want.len() == data.len());
                let mut got = b"x".to_vec();
                let res = Reader::new(&s[..]).append_to(&mut got, None, threads);
                assert!(got[1..] == *want, "{level:?}: append_to: {res:?}");
                assert_eq!(res.is_ok(), want.len() == data.len());
            }
        }
    }
}

/// A panic in a callback unwinds `append_to` and `append_decompressed`, which must not hang on
/// their threads.
#[test]
#[cfg_attr(target_arch = "wasm32", ignore = "requires panic = unwind")]
fn append_callback_panic_returns() {
    let mut w = WriterBuilder::new()
        .block_size(4 << 10)
        .build(Vec::new())
        .unwrap();
    w.write_all(&records(1, 20 << 10)).unwrap();
    w.add_user_chunk(MIN_USER_SKIPPABLE_CHUNK, b"boom").unwrap();
    w.write_all(&records(2, 20 << 10)).unwrap();
    let stream = w.finish().unwrap();
    let builder = || {
        ReaderBuilder::new().user_chunk_callback(MIN_USER_SKIPPABLE_CHUNK, |_, _| panic!("boom"))
    };
    for to in [false, true] {
        let s = stream.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let res = std::panic::catch_unwind(|| {
                let mut out = Vec::new();
                if to {
                    builder()
                        .build(&s[..])
                        .unwrap()
                        .append_to(&mut out, None, 2)
                } else {
                    append_decompressed(&mut out, &s, None, 2, builder())
                }
            });
            let _ = tx.send(res.is_err());
        });
        let panicked = rx.recv_timeout(std::time::Duration::from_secs(10));
        assert_eq!(panicked, Ok(true), "append_to {to}: must unwind, not hang");
    }
}

/// The first block that fails decides the error and where `dst` ends, also when a later block
/// fails after it: a small damaged block early, and a large damaged one last, which decodes
/// longer, end as `read` does, on several threads, run after run.
#[test]
#[cfg_attr(miri, ignore = "decodes 1 MiB blocks")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn earliest_failure_wins() {
    const BS: usize = 64 << 10;
    let small = encode(&records(1, 3 * BS), WriterBuilder::new().block_size(BS));
    let large = encode(
        &records(2, 1 << 20),
        WriterBuilder::new().block_size(1 << 20),
    );
    let mut s = [&small[..], &large].concat();
    // The checksums of the second block of the first stream and of the block of the second.
    let (c, l) = (chunk_starts(&small), chunk_starts(&large));
    s[c[2] + CHUNK_HEADER_SIZE] ^= 1;
    s[small.len() + l[1] + CHUNK_HEADER_SIZE] ^= 1;
    let mut want = Vec::new();
    let e = Reader::new(&s[..]).read_to_end(&mut want).unwrap_err();
    assert!(
        matches!(stream_err(&e), Some(Error::Crc)) && want.len() == BS,
        "{e}"
    );
    for threads in [2, 4, 8] {
        for run in 0..10 {
            let mut got = Vec::new();
            let e = append_decompressed(&mut got, &s, None, threads, ReaderBuilder::new());
            let tag = format!("{threads} threads, run {run}");
            assert!(
                e.is_err() && got == want,
                "append_decompressed, {tag}: {} bytes",
                got.len()
            );
            // Room for all, so the blocks decode in one batch.
            let mut got = Vec::with_capacity(2 << 20);
            let e = Reader::new(&s[..]).append_to(&mut got, None, threads);
            assert!(
                e.is_err() && got == want,
                "append_to, {tag}: {} bytes",
                got.len()
            );
        }
    }
}

/// `append_decompressed` on one thread decodes without spawning one, so it runs on
/// wasm32-wasip1: valid and damaged streams of MinLZ and SIMD blocks, as `read` does.
#[test]
fn append_decompressed_one_thread() {
    let data = [
        records(1, 20 << 10),
        random(1, 4 << 10),
        records(2, 8 << 10),
    ]
    .concat();
    for level in [Level::Balanced, Level::BalancedSimd] {
        let stream = encode(&data, WriterBuilder::new().block_size(4 << 10).level(level));
        let mut got = b"x".to_vec();
        append_decompressed(&mut got, &stream, None, 1, ReaderBuilder::new()).unwrap();
        assert!(got[1..] == *data, "{level:?}");
        let mut bad = stream.clone();
        bad[chunk_starts(&stream)[4] - 2] ^= 1;
        let mut want = Vec::new();
        assert!(Reader::new(&bad[..]).read_to_end(&mut want).is_err());
        let mut got = Vec::new();
        assert!(append_decompressed(&mut got, &bad, None, 1, ReaderBuilder::new()).is_err());
        assert!(
            got == want,
            "{level:?} damaged: {} bytes, read {}",
            got.len(),
            want.len()
        );
    }
}

/// `append_to` fails with `InvalidInput` while the reader holds decoded bytes that `read` hasn't
/// returned, and once they are read, appends the rest.
#[test]
#[cfg_attr(miri, ignore = "decodes 100 KB")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn append_to_after_read() {
    const BS: usize = 16 << 10;
    let data = records(1, 100 << 10);
    let s = encode(&data, WriterBuilder::new().block_size(BS));
    let mut r = Reader::new(&s[..]);
    let mut got = vec![0; BS];
    r.read_exact(&mut got[..100]).unwrap();
    let e = r.append_to(&mut Vec::new(), None, 2).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
    r.read_exact(&mut got[100..]).unwrap();
    r.append_to(&mut got, None, 2).unwrap();
    assert!(got == data);
    assert_eq!(r.current_offset(), data.len() as u64);
    assert_eq!(r.read(&mut [0; 1]).unwrap(), 0);
}

/// Ports `TestAppendToEarlyErrors`, without the S2 stream: errors that `append_decompressed` and
/// `append_to` report without decoding: a bad option, and an uncompressed block over the limit,
/// before its data is read.
#[test]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn append_early_errors() {
    let bad = ReaderBuilder::new().max_block_size(0);
    let e = append_decompressed(&mut Vec::new(), &[], None, 2, bad).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::InvalidInput);

    // An uncompressed block cut after its checksum.
    let stored = encode(
        &vec![0; 64 << 10],
        WriterBuilder::new().uncompressed().block_size(64 << 10),
    );
    let at = CHUNK_HEADER_SIZE + read_chunk_len(&stored[1..]);
    assert_eq!(stored[at], CHUNK_TYPE_UNCOMPRESSED_DATA);
    let cut = &stored[..at + CHUNK_HEADER_SIZE + CHECKSUM_SIZE];
    let e = Reader::new(cut)
        .append_to(&mut Vec::new(), Some(0), 2)
        .unwrap_err();
    assert!(is_too_large(&e), "{e}");
}

/// Ports `TestAppendToKeptBuffers`: `append_to` keeps at most 64 MiB of buffers, counting the
/// output buffers that `decode_concurrent` left on the reader, which keeps buffers too.
#[test]
#[cfg_attr(miri, ignore = "decodes 8 MiB")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn append_to_kept_buffers() {
    let data = records(1, 8 << 20);
    let stream = encode(&data, WriterBuilder::new().block_size(1 << 20));
    let kept = |r: &Reader<&[u8]>| {
        let n: usize = r.dc_in.iter().map(Vec::capacity).sum();
        n + r.dc_out.iter().map(Pooled::capacity).sum::<usize>()
    };
    let mut r = Reader::new(&stream[..]);
    r.dc_out = (0..KEEP_BUF_MAX / (8 << 20))
        .map(|_| DecBuf::with_capacity(8 << 20))
        .collect();
    let mut got = Vec::new();
    r.append_to(&mut got, None, 4).unwrap();
    assert!(got == data);
    let n = kept(&r);
    assert!(n <= KEEP_BUF_MAX && !r.dc_in.is_empty(), "kept {n} bytes");

    let mut r = Reader::new(&stream[..]);
    let got = r.decode_concurrent(Vec::new(), 4).unwrap().writer;
    assert!(got == data);
    let n = kept(&r);
    assert!(n <= KEEP_BUF_MAX && !r.dc_out.is_empty(), "kept {n} bytes");
}

/// Ports `TestDecodeConcurrentCallbackError`: a callback error after some blocks ends
/// `decode_concurrent`, `append_to` and `append_decompressed` with that error, after exactly the
/// blocks before the chunk.
#[test]
#[cfg_attr(miri, ignore = "decodes 512 KiB with up to 16 threads")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn callback_error_after_blocks() {
    const BS: usize = 64 << 10;
    let data = records(1, 8 * BS);
    let mut w = WriterBuilder::new()
        .block_size(BS)
        .build(Vec::new())
        .unwrap();
    w.write_all(&data[..3 * BS]).unwrap();
    w.flush().unwrap();
    w.add_user_chunk(MIN_USER_SKIPPABLE_CHUNK, b"chunk")
        .unwrap();
    w.write_all(&data[3 * BS..]).unwrap();
    let stream = w.finish().unwrap();
    let builder = || {
        ReaderBuilder::new().user_chunk_callback(MIN_USER_SKIPPABLE_CHUNK, |_, _| {
            Err(io::Error::other("callback"))
        })
    };
    let want = &data[..3 * BS];
    for threads in [2, 16] {
        let mut out = Vec::new();
        let res = builder()
            .build(&stream[..])
            .unwrap()
            .decode_concurrent(&mut out, threads);
        let e = res.unwrap_err();
        assert!(
            e.to_string() == "callback" && out == want,
            "decode_concurrent({threads}): {e}"
        );
        let mut got = Vec::new();
        let e = builder()
            .build(&stream[..])
            .unwrap()
            .append_to(&mut got, None, threads)
            .unwrap_err();
        assert!(
            e.to_string() == "callback" && got == want,
            "append_to({threads}): {e}"
        );
        let mut got = Vec::new();
        let e = append_decompressed(&mut got, &stream, None, threads, builder()).unwrap_err();
        assert!(
            e.to_string() == "callback" && got == want,
            "append_decompressed({threads}): {e}"
        );
    }
}

/// Ports `TestReaderDictReuse`: streams after one another that embed the same dictionary share
/// one copy of it, which the blocks that `append_decompressed` reads hold until it decodes them.
#[test]
#[cfg_attr(miri, ignore = "encodes 160 KB with dictionaries")]
fn dict_reuse() {
    let mut stream = Vec::new();
    for i in 0..4 {
        let d = Dict::from_content(&records(1 + i / 2, 4 << 10), None).unwrap();
        stream.extend(Cfg::new(&d, 16 << 10).write(&records(5, 40 << 10)));
    }
    let mut r = Reader::new(&stream[..]);
    let mut seen = HashMap::new();
    let mut blocks = 0;
    while let Some(b) = r.next_block(take).unwrap() {
        if b.src.is_none() {
            take(&mut r.r, b.n).unwrap();
        }
        let Some(d) = b.dict else { continue };
        let t = *seen.entry(d.id()).or_insert(d.tag());
        assert!(d.is(&t), "block {blocks}: another copy of the dictionary");
        blocks += 1;
    }
    assert!(
        seen.len() == 2 && blocks >= 4,
        "{blocks} blocks, {} dictionaries",
        seen.len()
    );
}

/// Ports `TestAppendDecompressedDictBatches`: `append_decompressed` decodes the blocks it has
/// read before their dictionaries take more than 64 MiB, and reads on: many streams with phrase
/// books of their own decode in batches, where max and errors stop it as in one, with the output
/// before them.
#[test]
#[cfg_attr(miri, ignore = "300 dictionaries of 256 KiB")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn dict_batches() {
    const N: usize = 300;
    let src = b"abcdefgh abcdefgh abcdefgh";
    let (mut stream, mut starts) = (Vec::new(), Vec::new());
    for i in 0..N {
        let d = Dict::with_phrases(format!("c{i:04}").as_bytes(), None, &[b"abcdefgh "]);
        let mut c = Cfg::new(&d, 4 << 10);
        c.level = Some(Level::Smallest);
        starts.push(stream.len());
        stream.extend(c.write(src));
    }
    let want = src.repeat(N);
    for threads in [1, 4] {
        BATCHES.with(|b| b.borrow_mut().clear());
        let mut got = Vec::new();
        append_decompressed(&mut got, &stream, None, threads, ReaderBuilder::new()).unwrap();
        assert!(got == want, "{threads} threads");
        let held = BATCHES.with(|b| b.take());
        assert!(
            held.len() >= 2 && held.iter().all(|&h| h <= KEEP_BUF_MAX),
            "{threads} threads: batches holding {held:?} bytes of dictionaries"
        );
        for k in [100, N - 1] {
            let mut got = Vec::new();
            let max = Some(k * src.len());
            let e = append_decompressed(&mut got, &stream, max, threads, ReaderBuilder::new());
            assert!(
                e.as_ref().is_err_and(is_too_large) && got == want[..k * src.len()],
                "{threads} threads, max {max:?}: {} bytes, {e:?}",
                got.len()
            );
        }
        // A damaged block in the first batch, and in the last.
        for k in [10, N - 10] {
            let mut bad = stream.clone();
            let c = chunk_starts(&bad[starts[k]..]);
            assert_eq!(bad[starts[k] + c[2]], CHUNK_TYPE_MINLZ_COMPRESSED_DATA);
            bad[starts[k] + c[3] - 1] ^= 1;
            let mut want_bad = Vec::new();
            let read = Reader::new(&bad[..]).read_to_end(&mut want_bad);
            let mut got = Vec::new();
            let e = append_decompressed(&mut got, &bad, None, threads, ReaderBuilder::new());
            assert!(
                e.is_err() && read.is_err() && got == want_bad && got.len() == k * src.len(),
                "{threads} threads, stream {k} damaged: {} bytes, {e:?}; read {} bytes",
                got.len(),
                want_bad.len()
            );
        }
    }
}

/// Ports `TestDictHeldComment`: the memory counted for a dictionary with a comment includes the
/// comment and the copy of the dictionary without it.
#[test]
fn dict_held_comment() {
    let d = Dict::from_content(&records(1, 16 << 10), None).unwrap();
    let comment = "a comment ".repeat(1000);
    let dc = d.with_comment(&comment).unwrap();
    let (got, want) = (dc.held() - d.held(), dc.as_bytes().len() + comment.len());
    assert!(
        got >= want,
        "the comment adds {got} bytes, want at least {want}"
    );
}
