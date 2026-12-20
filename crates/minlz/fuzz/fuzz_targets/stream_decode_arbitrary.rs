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

//! Decoder robustness fuzzer.  Feeds arbitrary bytes to both the
//! single-threaded `Reader::read_to_end` and the multi-threaded
//! `Reader::decode_concurrent`, `Reader::append_to` and
//! `append_decompressed`.  Either must return `Ok` or `Err` — never
//! panic / OOB-read / deadlock — and, as Go's `FuzzStreamDecode`, they
//! agree on success and output.  The append decoders return the blocks
//! before an error, as `read` does, and with a limit one byte below the
//! output, every block but the last.  On streams that decode, `skip` to
//! the middle continues as the full decode does.
//!
//! The first byte picks the worker count for the MT path (bits 0-1),
//! whether checksums and hashes are ignored (bit 2), which lets mutated
//! chunks reach the block decoders, and a 1 MiB maximum block size (bit 3).
//! Go's fuzzer always does both.  The rest is fed verbatim as a
//! potential MinLZ stream.  Cap is 9 MiB so libfuzzer mutations can reach
//! the > MAX_BLOCK_SIZE multi-block territory when `-max_len` is set
//! accordingly.
//!
//! Corpus: see fuzz/RUNBOOK.md §1.

#![no_main]

use std::io::Read;
use std::time::{Duration, Instant};

use libfuzzer_sys::fuzz_target;
use minlz::stream::{Error, MAX_BLOCK_SIZE, ReaderBuilder, append_decompressed};

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 9 * 1024 * 1024 {
        return;
    }
    let threads = ((data[0] & 0x3) as usize) + 1; // 1..=4
    let ignore_crc = data[0] & 0x4 != 0;
    let small = data[0] & 0x8 != 0;
    let payload = &data[1..];
    let builder = || {
        let b = ReaderBuilder::new();
        let b = if ignore_crc { b.ignore_crc() } else { b };
        if small { b.max_block_size(1 << 20) } else { b }
    };
    let reader = || builder().build(payload).unwrap();

    // 1) Single-threaded decoder. Stream output is unbounded (an 18-byte chunk can decode to
    //    8 MiB), so skip inputs that decode to more than MAX_OUT: they only cost memory and time,
    //    and would trip libFuzzer's malloc limit and the deadlock guard below.
    const MAX_OUT: u64 = 64 << 20;
    let mut out = Vec::new();
    let read = reader().take(MAX_OUT + 1).read_to_end(&mut out);
    if out.len() as u64 > MAX_OUT {
        return;
    }
    // 2) Multi-threaded decoder, with a wall-clock guard to catch
    //    pipeline deadlocks (libfuzzer's own 25s timeout also fires).
    let start = Instant::now();
    let conc = reader().decode_concurrent(Vec::new(), threads);
    assert!(
        start.elapsed() < Duration::from_secs(10),
        "MT decode_concurrent ran > 10s on payload len={} — possible deadlock",
        payload.len()
    );
    assert_eq!(read.is_ok(), conc.is_ok(), "{read:?} vs {conc:?}");
    if let Ok(conc) = conc {
        assert!(
            conc.writer == out,
            "Read and decode_concurrent output differ"
        );
    }

    // append_decompressed and append_to return the blocks before an error, as Read does. The
    // limit keeps the walk of append_decompressed, which decodes no block, from growing its
    // output for blocks after one that Read failed to decode; Read returned less than it.
    let max = Some(MAX_OUT as usize);
    let mut app = Vec::new();
    let res = append_decompressed(&mut app, payload, max, threads, builder());
    let mut app_to = Vec::new();
    let res_to = reader().append_to(&mut app_to, max, threads);
    for (name, b, res) in [
        ("append_decompressed", &app, res),
        ("append_to", &app_to, res_to),
    ] {
        assert_eq!(read.is_ok(), res.is_ok(), "{name}: {read:?} vs {res:?}");
        assert!(*b == out, "{name}: {} bytes, Read {}", b.len(), out.len());
    }
    if read.is_err() {
        return;
    }
    // A limit one byte below the output keeps every block but the last.
    if !out.is_empty() {
        // Read returns one whole block per call into a buffer that holds any block.
        let (mut r, mut p, mut last) = (reader(), vec![0; MAX_BLOCK_SIZE], 0);
        while let Ok(n @ 1..) = r.read(&mut p) {
            last = n;
        }
        let mut got = Vec::new();
        let res = append_decompressed(&mut got, payload, Some(out.len() - 1), threads, builder());
        let too_large = res.as_ref().is_err_and(|e| {
            let e = e.get_ref().and_then(|i| i.downcast_ref::<Error>());
            matches!(e, Some(Error::TooLarge))
        });
        assert!(
            too_large && got == out[..out.len() - last],
            "append_decompressed max {}: {} bytes, {res:?}",
            out.len() - 1,
            got.len()
        );
    }

    // 3) Skip doesn't decode skipped blocks, so it only must match Read on valid streams.
    let skip = payload.len() / 2;
    let mut r = reader();
    let res = r.skip(skip as u64);
    if skip > out.len() {
        assert!(res.is_err(), "skip past the end");
        return;
    }
    res.expect("skip");
    let mut tail = Vec::new();
    r.read_to_end(&mut tail).expect("read after skip");
    assert!(tail == out[skip..], "skip mismatch");
});
