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

//! Tests of the encoder options, from Go's `TestEncodeOpt` and `TestWriterEncodeOptions`.

use std::io::{self, Write};

use super::*;
use crate::stream::{MtWriterBuilder, WriterBuilder};

/// One step out of range of each option.
const OUT_OF_RANGE: [EncodeOptions; 7] = [
    EncodeOptions::new().no_overlap(4),
    EncodeOptions::new().split_long(3),
    EncodeOptions::new().max_length(4),
    EncodeOptions::new().entropy_limit(7),
    EncodeOptions::new().op_cost(5),
    EncodeOptions::new().limit_back_ref(4),
    EncodeOptions::new().min_match(6),
];

/// The highest step of each option.
const TOP: EncodeOptions = EncodeOptions::new()
    .no_overlap(3)
    .split_long(2)
    .max_length(3)
    .entropy_limit(6)
    .op_cost(4)
    .limit_back_ref(3)
    .min_match(5);

/// A step out of range fails each encode that takes it, also at a classic level and with a
/// dictionary, and the writers' builders; the highest steps don't.
#[test]
fn encode_opt_range() {
    let src = b"an option out of range, ".repeat(20);
    let d = Dict::from_content(&src[..100], None).unwrap();
    let mut dst = Vec::new();
    for o in OUT_OF_RANGE {
        for level in [Level::Balanced, Level::BalancedSimd] {
            let id = format!("{o:?} level {level:?}");
            let err = encode_opt(&mut dst, &src, level, &o).unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)), "{id}: {err}");
            let err = append_encoded_opt(&mut dst, &src, level, &o).unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)), "{id}: {err}");
            let err = d.encode(&mut dst, &src, level, Some(&o)).unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)), "{id}: {err}");
            let err = WriterBuilder::new()
                .level(level)
                .encode_options(o)
                .build(io::sink());
            assert_eq!(
                err.err().map(|e| e.kind()),
                Some(io::ErrorKind::InvalidInput),
                "{id}"
            );
            let err = MtWriterBuilder::new()
                .level(level)
                .encode_options(o)
                .build(io::sink());
            assert_eq!(
                err.err().map(|e| e.kind()),
                Some(io::ErrorKind::InvalidInput),
                "{id}"
            );
        }
    }
    let mut out = Vec::new();
    for level in [Level::Balanced, Level::BalancedSimd, Level::SmallestSimd] {
        encode_opt(&mut dst, &src, level, &TOP).unwrap();
        decode(&mut out, &dst).unwrap();
        assert_eq!(out, src, "level {level:?}");
        d.encode(&mut dst, &src, level, Some(&TOP)).unwrap();
        d.decode(&mut out, &dst).unwrap();
        assert_eq!(out, src, "level {level:?} with a dictionary");
        let mut w = WriterBuilder::new()
            .level(level)
            .encode_options(TOP)
            .build(Vec::new())
            .unwrap();
        w.write_all(&src).unwrap();
        w.finish().unwrap();
    }
}

/// Of big_chunks(true) and small_chunks(true), the last one applies, and turning one off leaves
/// the other as it is.
#[test]
fn encode_opt_chunks_last_wins() {
    let o = EncodeOptions::new();
    for (o, big, small) in [
        (o.small_chunks(true).big_chunks(true), true, false),
        (o.big_chunks(true).small_chunks(true), false, true),
        (o.big_chunks(true).small_chunks(false), true, false),
        (o.small_chunks(true).big_chunks(false), false, true),
    ] {
        assert_eq!((o.big_chunks, o.small_chunks), (big, small), "{o:?}");
    }
}
