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

//! Go's `FuzzEncodingBlocks`: encode arbitrary bytes (up to `MAX_BLOCK_SIZE`) at every level,
//! classic and SIMD, then at the SIMD levels again with the encode options the input picks, the
//! slow ultra levels up to [`ULTRA_MAX`], and decode them back. A SIMD
//! block must decode on every exec tier and with the strict reference decoder, and no block may
//! exceed `max_encoded_len`. As in Go, decode outputs are filled with garbage first; `encode`
//! zeroes its own, and `encode_chunk_body_reuses_dirty_buffer` covers the encoders on dirty
//! buffers. Each output has exactly the capacity its coder asks for, so ASan flags writes past it.
//!
//! Seeds: raw inputs, see `RUNBOOK.md` §1.
//!
//! Run with `cargo +nightly fuzz run roundtrip -- -max_total_time=60`.

#![no_main]

mod common;

use libfuzzer_sys::fuzz_target;
use minlz::reference::decode_simd_block_strict;
use minlz::{EncodeOptions, Level, encode_opt, max_encoded_len, xxh3};

const LEVELS: [Level; 13] = [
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
    Level::SuperFastSimdDelta,
    Level::FastestSimdDelta,
    Level::BalancedSimdDelta,
];

/// The largest input of the ultra levels, Go's with `-short`: they encode a few MB/s, and much
/// slower under ASan.
const ULTRA_MAX: usize = 64 << 10;

fuzz_target!(|data: &[u8]| {
    if data.len() > minlz::MAX_BLOCK_SIZE {
        return;
    }
    let mel = max_encoded_len(data.len()).unwrap();
    // `encode` reserves the encoders' room past `max_encoded_len` itself.
    let mut enc = Vec::new();
    // Both decoders write exactly the output, so this never grows.
    let mut dec = Vec::with_capacity(data.len());
    let opts = common::encode_opts(xxh3::hash(data) as u32);
    let none = EncodeOptions::new();
    let simd = LEVELS.iter().filter(|l| l.is_simd());
    for (level, o) in LEVELS.iter().map(|l| (l, &none)).chain(simd.map(|l| (l, &opts))) {
        if matches!(level, Level::Ultra | Level::UltraSimd) && data.len() > ULTRA_MAX {
            continue;
        }
        let ctx = (level, o);
        encode_opt(&mut enc, data, *level, o).expect("encode");
        assert!(
            enc.len() <= mel,
            "{ctx:?}: {} bytes, max_encoded_len {mel}",
            enc.len()
        );
        if common::is_simd(&enc) {
            common::decode_tiers(&ctx, &enc, Ok(data), &mut dec, 0xfe);
            let r = decode_simd_block_strict(&enc);
            assert!(r.as_deref() == Ok(data), "{ctx:?}: reference {:?}", r.err());
        } else {
            common::garbage(&mut dec, 0xfe);
            minlz::decode(&mut dec, &enc).expect("decode");
            assert!(dec == data, "{ctx:?}: mismatch");
        }
    }
});
