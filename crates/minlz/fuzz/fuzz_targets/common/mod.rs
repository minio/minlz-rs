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

//! Checks shared by the block targets. ASan's redzones around libFuzzer's exact-size input
//! and around exact-capacity outputs stand in for the guard pages of Go's fuzzers.

// Each target uses a subset.
#![allow(dead_code)]

use std::fmt::Debug;

use minlz::{EncodeOptions, cpu};

/// Reports whether `b` has a SIMD block header: a zero byte, then a size varint of at least
/// 1 << 24, as the decoder tells them apart.
pub fn is_simd(b: &[u8]) -> bool {
    let mut v = 0u64;
    for (i, &c) in b.iter().skip(1).take(10).enumerate() {
        v |= u64::from(c & 0x7f) << (7 * i);
        if c < 0x80 {
            return b[0] == 0 && v >= 1 << 24;
        }
    }
    false
}

/// Go's `binary.Uvarint`: the value and its size, or `None` if `b` holds no varint of 64 bits.
pub fn uvarint(b: &[u8]) -> Option<(u64, usize)> {
    let mut v = 0u64;
    for (i, &c) in b.iter().take(10).enumerate() {
        if c < 0x80 {
            return (i < 9 || c <= 1).then_some((v | u64::from(c) << (7 * i), i + 1));
        }
        v |= u64::from(c & 0x7f) << (7 * i);
    }
    None
}

/// Returns the dictionary `b` without its comment section and flag, if it has a comment section
/// that fits in it.
pub fn without_comment(b: &[u8]) -> Option<Vec<u8>> {
    let (&flags, rest) = b.get(8..)?.split_first()?;
    let (v, n) = uvarint(rest).filter(|_| flags & 8 != 0)?;
    let after = rest.get(n..)?.get(usize::try_from(v).ok()?..)?;
    Some([&b[..8], &[flags & !8], after].concat())
}

/// Sets the ID of the dictionary `b` to the hash of its bytes after the ID, without the comment
/// section if it has one (Go's `testDictID`, `SPEC_DICT.md` 1.1), so that mutants pass the ID
/// check. The parsers are tested on wrong IDs in the crate.
pub fn fix_id(b: &[u8]) -> Vec<u8> {
    let mut b = b.to_vec();
    if b.len() >= 8 {
        let id = minlz::xxh3::hash(&without_comment(&b).as_deref().unwrap_or(&b)[8..]);
        b[..8].copy_from_slice(&id.to_le_bytes());
    }
    b
}

/// Returns the type and the decoded size in the header of `b`, a block that starts with its
/// indicator byte, if it is a block that uses a dictionary: of type 2 or more, which the
/// dictionary decoders handle.
pub fn dict_block(b: &[u8]) -> Option<(u8, usize)> {
    let (v, _) = uvarint(b.strip_prefix(&[0])?)?;
    (v >> 24 >= 2 && v <= u64::from(u32::MAX))
        .then_some(((v >> 24) as u8, (v & 0xff_ffff) as usize))
}

/// Returns an option of every kind, at the steps that h picks, so an input picks its options
/// (Go's `fuzzEncodeOpts`).
pub fn encode_opts(h: u32) -> EncodeOptions {
    let o = EncodeOptions::new()
        .split_long(((h >> 1) % 3) as u8)
        .entropy_limit(((h >> 3) % 7) as u8)
        .op_cost(((h >> 6) % 5) as u8)
        .limit_back_ref((h >> 9 & 3) as u8)
        .min_match(((h >> 11) % 6) as u8)
        .delta(h >> 14 & 1 == 0)
        .big_chunks(h >> 15 & 1 != 0)
        .max_length((h >> 18 & 3) as u8)
        .no_overlap((h & 1 | h >> 22 & 2) as u8)
        .small_chunks(h >> 24 & 1 != 0)
        .near_align(h >> 16 & 1 != 0)
        .shape_tables(h >> 17 & 1 != 0);
    // Rarely, as it leaves the other options with nothing to do.
    o.literals_only(h >> 20 & 7 == 0)
}

/// Fills `dst` with `fill` to its capacity, so output must not depend on what dst held, as Go's
/// fuzzers fill dst before decoding. `decode` decodes SIMD blocks over the fill, and classic
/// blocks into the memory under it; `encode` zeroes its output first.
pub fn garbage(dst: &mut Vec<u8>, fill: u8) {
    dst.clear();
    dst.resize(dst.capacity(), fill);
}

/// Decodes `block` into `dst` on every exec tier, each with the pivco tier of its instruction
/// set, which must all return `want`. `ctx` names the case in failures.
pub fn decode_tiers(
    ctx: &dyn Debug,
    block: &[u8],
    want: Result<&[u8], &str>,
    dst: &mut Vec<u8>,
    fill: u8,
) {
    cpu::fuzz_tiers(|tiers| {
        garbage(dst, fill);
        let got = minlz::decode(dst, block);
        assert_eq!(
            got.is_ok(),
            want.is_ok(),
            "{ctx:?}, tiers {tiers:?}: err {got:?}, want err {:?}",
            want.err()
        );
        if let Ok(w) = want {
            assert!(dst[..] == *w, "{ctx:?}, tiers {tiers:?}: output mismatch");
        }
    });
}
