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

//! Go's `FuzzDictDecodeMinLZ` and `FuzzDictDecodeSIMD`: a block that uses a dictionary must
//! decode as the reference decoder decodes it, or fail as it does, with `Dict::decode` in place
//! and after the content, with a `DictDecoder`, and after the content in dst, as stream readers
//! decode. SIMD blocks decode on every exec tier, each with the pivco tier of its instruction set.
//! The outputs of `Dict::decode` and after the content in dst have exactly their size as
//! capacity, so writes past them are heap overflows under ASan, and `Dict::decode` gets them
//! filled with garbage, which varies between decodes.
//!
//! The input is a selector byte, then:
//! - below 0x80: the block, with dictionary `selector % n` of the `n` of
//!   `tests/fixtures/dict.zip`, in the order of the zip;
//! - from 0x80: the size of a dictionary in 3 bytes, little-endian, the dictionary, whose ID is
//!   set as `dict_parse` sets it, and the block. Both parsers must agree on accepting it.
//!
//! Blocks of types 0 and 1, which `decode_arbitrary` and `simd_decode` cover, are skipped, and
//! so are SIMD blocks of more than 1 MiB.
//!
//! Seeds: blocks of the fixtures and of the reference's vectors, see `RUNBOOK.md` §1.
//!
//! Run with `cargo +nightly fuzz run dict_decode -- -max_total_time=60`.

#![no_main]

mod common;
#[allow(dead_code)]
#[path = "../../src/unzip.rs"]
mod unzip;

use std::fmt::Debug;
use std::sync::OnceLock;

use libfuzzer_sys::fuzz_target;
use minlz::reference::{RefDict, decode_block_dict, parse_dict};
use minlz::{Dict, Error, MAX_BLOCK_SIZE, cpu, max_encoded_len};

/// Larger SIMD blocks only cost memory: every check is per chunk or per literal block.
const MAX_SIMD: usize = 1 << 20;
/// The bytes in front of the content when decoding after it, which must stay.
const PRE: [u8; 7] = [0xa5; 7];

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

/// Checks a decode against the reference's result: `out` is its output, empty on error.
fn check(what: &dyn Debug, got: Result<(), Error>, out: &[u8], want: Result<&[u8], &str>) {
    assert_eq!(
        got.is_ok(),
        want.is_ok(),
        "{what:?}: err {got:?}, reference {:?}",
        want.err()
    );
    match want {
        Ok(w) => assert!(out == w, "{what:?}: output mismatch"),
        Err(_) => assert!(out.is_empty(), "{what:?}: output on error"),
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&sel, rest)) = data.split_first() else {
        return;
    };
    let parsed;
    let (d, rd, block) = if sel < 0x80 {
        let f = fixed();
        let (d, rd) = &f[sel as usize % f.len()];
        (d, rd, rest)
    } else {
        let Some((n, rest)) = rest.split_first_chunk::<3>() else {
            return;
        };
        let n = u32::from_le_bytes([n[0], n[1], n[2], 0]) as usize;
        let (b, block) = rest.split_at(n.min(rest.len()));
        let b = common::fix_id(b);
        let (d, rd) = (Dict::parse(&b), parse_dict(&b));
        assert_eq!(
            d.is_ok(),
            rd.is_ok(),
            "{:?}, reference {:?}",
            d.as_ref().err(),
            rd.as_ref().err()
        );
        let (Ok(d), Ok(rd)) = (d, rd) else {
            return;
        };
        parsed = (d, rd);
        (&parsed.0, &parsed.1, block)
    };
    let Some((typ, size)) = common::dict_block(block) else {
        return;
    };
    let simd = typ == 2 || typ == 4;
    if block.len() > max_encoded_len(MAX_BLOCK_SIZE).unwrap() || simd && size > MAX_SIMD {
        return;
    }
    let want = decode_block_dict(block, Some(rd));
    let want = want.as_deref().map_err(String::as_str);
    let n = want.map_or(0, <[u8]>::len);
    let cont = rd.content();
    let mut fill = 0xfe ^ block.len() as u8;
    let mut run = |tiers: &dyn Debug| {
        for in_place in [true, false] {
            let mut dst = Vec::with_capacity(n);
            fill = fill.wrapping_add(0x35);
            common::garbage(&mut dst, fill);
            let got = d.fuzz_decode(&mut dst, block, in_place);
            check(&(tiers, "in place", in_place), got, &dst, want);
        }
        let mut dec = d.decoder();
        let got = dec.decode(block);
        let out = got.unwrap_or_default();
        check(&(tiers, "DictDecoder"), got.map(|_| ()), out, want);
        let mut dst = Vec::with_capacity(PRE.len() + cont.len() + n);
        dst.extend_from_slice(&PRE);
        dst.extend_from_slice(cont);
        let got = d.fuzz_append_decoded_after_content(&mut dst, block);
        let (front, out) = dst.split_at(PRE.len() + cont.len());
        assert!(
            front[..PRE.len()] == PRE && front[PRE.len()..] == *cont,
            "{tiers:?}: decoding after the content changed it"
        );
        check(&(tiers, "after the content"), got, out, want);
    };
    if simd {
        cpu::fuzz_tiers(&mut run);
    } else {
        run(&"classic");
    }
});
