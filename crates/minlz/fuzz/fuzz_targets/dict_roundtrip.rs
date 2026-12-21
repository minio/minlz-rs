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

//! Go's `FuzzDictEncodeContent` and `FuzzDictEncodePhrases`: the input encodes with a dictionary
//! at every level to a block of at most `max_encoded_len` bytes, which `Dict::decode` and the
//! reference decoder decode back to the input, then at the SIMD levels again with the encode
//! options the input picks. The ultra levels encode up to [`ULTRA_MAX`].
//!
//! The input is a selector byte, then:
//! - below 0x80: the data, with dictionary `selector % n` of the `n` of `tests/fixtures/dict.zip`,
//!   in the order of the zip, which have content, phrase books and dictionary tables;
//! - from 0x80: the size of a content in 3 bytes, little-endian, at most 128 KiB, the content,
//!   and the data. Bit 0 of the selector gives the content a repeat position, the content's
//!   size times the next byte over 256.
//!
//! Run with `cargo +nightly fuzz run dict_roundtrip -- -max_total_time=60`.

#![no_main]

mod common;
#[allow(dead_code)]
#[path = "../../src/unzip.rs"]
mod unzip;

use std::sync::OnceLock;

use libfuzzer_sys::fuzz_target;
use minlz::reference::{RefDict, decode_block_dict, parse_dict};
use minlz::{Dict, Error, Level, MAX_DICT_CONTENT_SIZE, max_encoded_len, xxh3};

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

/// The largest input of the ultra levels, as in `roundtrip`.
const ULTRA_MAX: usize = 64 << 10;

/// The dictionaries of the fixtures, parsed by both parsers.
fn fixed() -> &'static [(Dict, RefDict)] {
    static F: OnceLock<Vec<(Dict, RefDict)>> = OnceLock::new();
    F.get_or_init(|| {
        unzip::unzip(include_bytes!("../../tests/fixtures/dict.zip"))
            .into_iter()
            .filter(|(n, _)| n.starts_with("dicts/"))
            .map(|(n, b)| (Dict::parse(&b).expect(&n), parse_dict(&b).expect(&n)))
            .collect()
    })
}

fuzz_target!(|data: &[u8]| {
    let Some((&sel, rest)) = data.split_first() else {
        return;
    };
    let made;
    let (d, rd, src) = if sel < 0x80 {
        let f = fixed();
        let (d, rd) = &f[sel as usize % f.len()];
        (d, rd, rest)
    } else {
        let Some((n, rest)) = rest.split_first_chunk::<3>() else {
            return;
        };
        let n = (u32::from_le_bytes([n[0], n[1], n[2], 0]) as usize).min(MAX_DICT_CONTENT_SIZE);
        let (content, rest) = rest.split_at(n.min(rest.len()));
        let (repeat, src) = match rest.split_first() {
            Some((&r, src)) if sel & 1 != 0 && !content.is_empty() => {
                (Some(content.len() * r as usize / 256), src)
            }
            _ => (None, rest),
        };
        let d = Dict::from_content(content, repeat).expect("content and repeat position fit");
        let rd = parse_dict(d.as_bytes()).expect("the reference parses Dict::from_content");
        made = (d, rd);
        (&made.0, &made.1, src)
    };
    let mel = max_encoded_len(src.len()).unwrap();
    let (mut enc, mut out) = (Vec::new(), Vec::new());
    let opts = common::encode_opts(xxh3::hash(src) as u32);
    let simd = LEVELS.iter().filter(|l| l.is_simd());
    for (&level, o) in LEVELS.iter().map(|l| (l, None)).chain(simd.map(|l| (l, Some(&opts)))) {
        if matches!(level, Level::Ultra | Level::UltraSimd) && src.len() > ULTRA_MAX {
            continue;
        }
        let ctx = (level, o);
        match d.encode(&mut enc, src, level, o) {
            Ok(()) => {}
            Err(Error::TooLarge) if src.len() > minlz::MAX_BLOCK_SIZE - d.content_size() => {
                return;
            }
            Err(e) => panic!("{ctx:?}: {e}"),
        }
        assert!(
            enc.len() <= mel,
            "{ctx:?}: {} bytes, max {mel}",
            enc.len()
        );
        common::garbage(&mut out, 0xa5);
        d.decode(&mut out, &enc)
            .unwrap_or_else(|e| panic!("{ctx:?}: {e}"));
        assert!(out == src, "{ctx:?}: output mismatch");
        let r = decode_block_dict(&enc, Some(rd)).unwrap_or_else(|e| panic!("{ctx:?}: {e}"));
        assert!(r == src, "{ctx:?}: reference output mismatch");
    }
});
