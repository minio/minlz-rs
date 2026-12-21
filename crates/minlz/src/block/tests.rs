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

//! Block-level integration tests, ported from `minlz_test.go`.

use super::*;
use crate::Error;

/// Helper: encode + decode at a given level and compare.
fn roundtrip_at(input: &[u8], level: Level) -> Result<(), String> {
    let mut enc = Vec::new();
    encode(&mut enc, input, level).map_err(|e| format!("encode: {e:?}"))?;
    let mut dec = Vec::new();
    decode(&mut dec, &enc).map_err(|e| format!("decode: {e:?}"))?;
    if dec != input {
        return Err(format!(
            "mismatch: got {} bytes, want {} bytes",
            dec.len(),
            input.len()
        ));
    }
    Ok(())
}

/// Run a round-trip at levels 1-9, as Go's `roundtrip`, and at -1. As in Go, the ultra levels
/// only take inputs of up to 4 KiB: they are slow, and small inputs are what these tests are for.
///
/// Under miri, L3 and the SIMD levels are skipped: L3's only unsafe code
/// (`load32`/`load64`) is shared with L1+L2.  Native builds hit every level.
fn roundtrip(input: &[u8]) -> Result<(), String> {
    let levels: &[Level] = if cfg!(miri) {
        &[Level::SuperFast, Level::Fastest, Level::Balanced]
    } else {
        &[
            Level::SuperFast,
            Level::Fastest,
            Level::Balanced,
            Level::Smallest,
            Level::SuperFastSimd,
            Level::FastestSimd,
            Level::BalancedSimd,
            Level::SmallestSimd,
            Level::Ultra,
            Level::UltraSimd,
        ]
    };
    for &level in levels {
        if matches!(level, Level::Ultra | Level::UltraSimd) && input.len() > 4 << 10 {
            continue;
        }
        roundtrip_at(input, level).map_err(|e| format!("lvl {level:?}: {e}"))?;
    }
    Ok(())
}

/// Ports `TestMaxEncodedLen` from `minlz_test.go:45`.
#[test]
fn max_encoded_len_matches_go() {
    assert_eq!(max_encoded_len(0), Some(1));
    assert_eq!(max_encoded_len(1 << 5), Some((1 << 5) + 2));
    assert_eq!(max_encoded_len(MAX_BLOCK_SIZE), Some(MAX_BLOCK_SIZE + 2));
    assert_eq!(max_encoded_len(u32::MAX as usize), None);
    let sweep = if cfg!(miri) { 64 } else { 4096 };
    for i in 1..=sweep {
        assert_eq!(max_encoded_len(i), Some(i + 2));
    }
}

#[test]
fn level_discriminants_match_go() {
    for v in [-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 260, 261, 262] {
        let l = Level::try_from(v).unwrap();
        assert_eq!(l as i32, v, "{l:?}");
        assert_eq!(i32::from(l), v, "{l:?}");
    }
}

#[test]
fn level_is_simd() {
    for level in ALL_LEVELS {
        assert_eq!(
            level.is_simd(),
            i32::from(level) >= 4 && level != Level::Ultra,
            "{level:?}"
        );
    }
}

/// Ports `TestEmpty` from `minlz_test.go:199`.
#[test]
fn empty() {
    roundtrip(&[]).expect("empty roundtrip");
}

/// Ports `TestSmallCopy` from `minlz_test.go:205`.
#[test]
fn small_copy() {
    for i in 0..32 {
        let mut s = String::from("aaaa");
        s.push_str(&"b".repeat(i));
        s.push_str("aaaabbbb");
        roundtrip(s.as_bytes()).unwrap_or_else(|e| panic!("i={i}: {e}"));
    }
}

/// Cap iteration count under miri so tests still finish in reasonable time.
/// (Miri is 50-100× slower than native.)
fn cap(n: usize) -> usize {
    if cfg!(miri) { n.min(512) } else { n }
}

/// Ports `TestSmallRand` from `minlz_test.go:218`.
#[test]
fn small_rand() {
    let mut rng = Xor64::new(1);
    let mut n = 1;
    while n < cap(20_000) {
        let buf: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
        roundtrip(&buf).unwrap_or_else(|e| panic!("n={n}: {e}"));
        n += 23;
    }
}

/// Ports `TestSmallRegular` from `minlz_test.go:231`.
#[test]
fn small_regular() {
    let mut n = 1;
    while n < cap(20_000) {
        let buf: Vec<u8> = (0..n).map(|i| ((i % 10) as u8) + b'a').collect();
        roundtrip(&buf).unwrap_or_else(|e| panic!("n={n}: {e}"));
        n += 23;
    }
}

/// Ports `TestSmallRepeat` from `minlz_test.go:243`.
#[test]
fn small_repeat() {
    let mut n = 1;
    while n < cap(20_000) {
        let mut buf = vec![0u8; n];
        let half = n / 2;
        for (i, b) in buf[..half].iter_mut().enumerate() {
            *b = ((i * 255) / n) as u8;
        }
        for (i, b) in buf[half..].iter_mut().enumerate() {
            *b = ((i % 10) as u8) + b'a';
        }
        roundtrip(&buf).unwrap_or_else(|e| panic!("n={n}: {e}"));
        n += 23;
    }
}

/// Ports `TestInvalidVarint` from `minlz_test.go:258`.
///
/// In the Rust port (no Snappy/S2 fallback), the first three inputs all have
/// non-zero first bytes and are rejected outright with `Corrupt`.  We add
/// equivalent inputs prefixed with `\x00` so the varint logic itself is also
/// exercised.
#[test]
fn invalid_varint() {
    let cases: &[&[u8]] = &[
        // Inputs from Go (no leading 0 — rejected as not-minlz).
        b"\xff",
        b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x00",
        b"\x80\x80\x80\x80\x10",
        // MinLZ-prefixed equivalents.
        b"\x00\xff",
        b"\x00\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x00",
        b"\x00\x80\x80\x80\x80\x10",
    ];
    for input in cases {
        let err = decoded_len(input).expect_err("expected an error");
        assert!(matches!(err, Error::Corrupt(_)), "input={input:?}");
    }
}

/// Decoded zero-byte block accepts `[0x00]` and refuses `[]`.
#[test]
fn decoded_len_minimal() {
    assert_eq!(decoded_len(&[0x00]).unwrap(), 0);
    assert!(matches!(decoded_len(&[]).unwrap_err(), Error::Corrupt(_)));
    // `[0x00, 0x00]` declares length 0 with no body — Go rejects this.
    assert!(matches!(
        decoded_len(&[0x00, 0x00]).unwrap_err(),
        Error::Corrupt(_)
    ));
    // `[0x00, 0x00, 'A']` decodes to a 1-byte literal block.
    assert_eq!(decoded_len(&[0x00, 0x00, b'A']).unwrap(), 1);
}

/// 0-byte and 1-byte inputs survive the round-trip at every level.
#[test]
fn tiny_roundtrips() {
    roundtrip(b"").unwrap();
    roundtrip(b"a").unwrap();
    roundtrip(b"ab").unwrap();
    roundtrip(b"abc").unwrap();
}

/// Mid-size deterministic round-trip exercising L1's 64K hash table.
#[test]
#[cfg_attr(miri, ignore = "32 KiB input × 3 levels is impractical under miri")]
fn medium_64k_roundtrip() {
    // 32 KiB of period-7 data — should compress heavily.
    let mut buf = Vec::with_capacity(32 << 10);
    while buf.len() < 32 << 10 {
        buf.extend_from_slice(b"foobar ");
    }
    roundtrip(&buf).unwrap();
}

/// Large round-trip exercising L1's >64K hash table.
#[test]
#[cfg_attr(miri, ignore = "128 KiB input × 3 levels is impractical under miri")]
fn large_big_roundtrip() {
    // 128 KiB of period-13 data.
    let mut buf = Vec::with_capacity(128 << 10);
    while buf.len() < 128 << 10 {
        buf.extend_from_slice(b"the quick brown fox ");
    }
    roundtrip(&buf).unwrap();
}

/// English pangram concatenated 100x — input that the Go noasm encoder
/// compresses heavily (≈99% reduction).  Used in two tests below.
const PANGRAM_PARTS: &[&[u8]] = &[
    b"The quick brown fox jumps over the lazy dog. ",
    b"Pack my box with five dozen liquor jugs. ",
    b"How quickly daft jumping zebras vex. ",
    b"Sphinx of black quartz, judge my vow. ",
    b"The five boxing wizards jump quickly.",
];

fn pangram_x(times: usize) -> Vec<u8> {
    let pat_len: usize = PANGRAM_PARTS.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(pat_len * times);
    for _ in 0..times {
        for p in PANGRAM_PARTS {
            out.extend_from_slice(p);
        }
    }
    out
}

/// Encoder must actually compress varied repetitive input (parity vs Go noasm).
///
/// Single-period input is covered by `l1_repeated_fragment_compresses`.
#[test]
#[cfg_attr(miri, ignore = "20 KiB input is impractical under miri")]
fn encoder_compresses_natural_repetition() {
    let buf = pangram_x(100);
    let mut enc = Vec::new();
    encode(&mut enc, &buf, Level::Fastest).unwrap();
    assert!(
        enc.len() < buf.len() / 10,
        "expected heavy compression, got enc={} src={}",
        enc.len(),
        buf.len()
    );
}

/// Differential: decode blocks produced by the Go `noasm` encoder
/// (`encode_l1.go:encodeBlockGo` / `encodeBlockGo64K`) and verify the
/// plaintext matches.  Fixtures captured with `go run -tags=noasm`.
#[test]
#[cfg_attr(miri, ignore = "200 KiB pangram fixture is impractical under miri")]
fn decode_go_noasm_fixtures() {
    let pangram_100 = pangram_x(100);
    let pangram_1000 = pangram_x(1000);
    let fixtures: &[(&[u8], &str)] = &[
        (
            &pangram_100,
            "00d89a01e89a54686520717569636b2062726f776e20666f78206a756d7073206f76657220746865206c617a7920646f672e205061636b206d7920626f782077697468206669766520646f7a656e206c6971756f72206a7567732e20486f7720717569636b6c792064616674206a756d70696e67207a6562726173207665782e20537068696e78206f6620626c61636b2071756172747a2c206a75646765206d7920766f772e20546865206669766520626f78696e672077697a617264730529492ef386006c792ef4634c2869636b6c792e",
        ),
        (
            &pangram_1000,
            "00f08a0ce88354686520717569636b2062726f776e20666f78206a756d7073206f76657220746865206c617a7920646f672e205061636b206d7920626f782077697468206669766520646f7a656e206c6971756f72206a7567732e20486f7720717569636b6c792064616674206a756d70696e67207a6562726173207665782e20537068696e78206f6620626c61636b2071756172747a2c206a75646765206d7920766f772e200128b86669766520626f78696e672077697a61726473206a756d70d118e386002efc7b04032869636b6c792e",
        ),
    ];
    for &(plain, hex_enc) in fixtures {
        let enc = hex_decode(hex_enc);
        let mut dec = Vec::new();
        decode(&mut dec, &enc).expect("decode go fixture");
        assert_eq!(dec.len(), plain.len(), "decoded length mismatch");
        assert_eq!(&dec[..], plain, "decoded contents mismatch");
    }
}

/// Differential: decode blocks produced by the Go ASM encoder.  The ASM
/// path uses different heuristics than `encodeBlockGo`, so this exercises
/// the decoder against a *different* valid wire format than our own
/// encoder produces.
#[test]
#[cfg_attr(miri, ignore = "32 KiB foobar fixture is impractical under miri")]
fn decode_go_asm_fixtures() {
    let foobar = repeat_bytes(b"foobar ", 32 << 10);
    let abc = repeat_bytes(b"abc", 16 << 10);
    let alpha = repeat_bytes(b"abcdefghijklmnopqrstuvwxyz", 1024);
    let fixtures: &[(&[u8], &str)] = &[
        (&foobar, "0080800230666f6f62617220b901f4c97f"),
        (&abc, "0080800110616263b900f4cd3f"),
        (
            &alpha,
            "008008c86162636465666768696a6b6c6d6e6f707172737475767778797a7906f4b603",
        ),
    ];
    for &(plain, hex_enc) in fixtures {
        let enc = hex_decode(hex_enc);
        let mut dec = Vec::new();
        decode(&mut dec, &enc).expect("decode go fixture");
        assert_eq!(dec.len(), plain.len(), "decoded length mismatch");
        assert_eq!(&dec[..], plain, "decoded contents mismatch");
    }
}

fn repeat_bytes(pat: &[u8], n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + pat.len());
    while v.len() < n {
        v.extend_from_slice(pat);
    }
    v.truncate(n);
    v
}

fn hex_decode(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

/// Ports `TestDecodeBlockOverlapping` from `decode_test.go:91`.
/// Tests RLE-style patterns (overlapping forward copies).
#[test]
#[cfg_attr(
    miri,
    ignore = "1 KiB-pattern roundtrips × 5 × 3 levels too slow for miri"
)]
fn decode_block_overlapping() {
    let patterns: &[Vec<u8>] = &[
        repeat_bytes(b"a", 1000),
        repeat_bytes(b"ab", 1000),
        repeat_bytes(b"abc", 999),
        repeat_bytes(b"abcd", 1000),
        repeat_bytes(b"abcdefg", 1001),
    ];
    for (i, pat) in patterns.iter().enumerate() {
        roundtrip(pat).unwrap_or_else(|e| panic!("pattern {i}: {e}"));
    }
}

/// Ports `TestDecodeBlockLongOffsets` from `decode_test.go:123`.
/// Tests Copy2/Copy3 offsets.
#[test]
#[cfg_attr(miri, ignore = "200 KiB random input too slow for miri")]
fn decode_block_long_offsets() {
    let size = 200_000;
    let mut data = vec![0u8; size];
    let mut rng = Xor64::new(123);
    for b in data.iter_mut() {
        *b = rng.next() as u8;
    }
    let pattern = b"REPEATED_PATTERN_DATA";
    for &off in &[100usize, 1000, 10_000, 65_000, 100_000] {
        if off + pattern.len() < size {
            data[off..off + pattern.len()].copy_from_slice(pattern);
            if off * 2 + pattern.len() < size {
                data[off * 2..off * 2 + pattern.len()].copy_from_slice(pattern);
            }
        }
    }
    roundtrip(&data).unwrap();
}

/// Ports `TestEncodeNoiseThenRepeats` from `minlz_test.go:783`.
/// First half incompressible, second half compressible — total < 75 % of input.
#[test]
#[cfg_attr(miri, ignore = "256 KiB+ inputs too slow for miri")]
fn encode_noise_then_repeats() {
    for &orig_len in &[256 * 1024usize, 2048 * 1024] {
        let mut src = vec![0u8; orig_len];
        let mut rng = Xor64::new(1);
        let half = orig_len / 2;
        for b in src[..half].iter_mut() {
            *b = rng.next() as u8;
        }
        for (i, b) in src[half..].iter_mut().enumerate() {
            *b = (i >> 8) as u8;
        }
        let mut enc = Vec::new();
        encode(&mut enc, &src, Level::Fastest).unwrap();
        let want_less_than = orig_len * 3 / 4;
        assert!(
            enc.len() < want_less_than,
            "orig_len={orig_len}: got {} encoded bytes, want less than {want_less_than}",
            enc.len()
        );
    }
}

/// Ports `TestEncodeHuge` from `encode_test.go:26`.
/// Encode + decode at MAX_BLOCK_SIZE for every level.
#[test]
#[cfg_attr(miri, ignore = "8 MiB input × 5 levels is impractical under miri")]
fn encode_huge() {
    let data = vec![0u8; MAX_BLOCK_SIZE];
    for &level in &[
        Level::SuperFast,
        Level::Fastest,
        Level::Balanced,
        Level::Smallest,
        Level::Ultra,
    ] {
        let mut enc = Vec::new();
        encode(&mut enc, &data, level).unwrap();
        let mut dec = Vec::new();
        decode(&mut dec, &enc).unwrap();
        assert_eq!(dec.len(), data.len(), "level {level:?}");
        assert!(enc.len() <= max_encoded_len(data.len()).unwrap());
    }
}

/// Ports `TestSizes` from `encode_test.go:75`.
/// `emit_copy_size(offset, length)` must equal `emit_copy(...)`'s output length
/// for every length 4..MAX_BLOCK_SIZE at three representative offsets.  Same
/// for `emit_repeat_size`.
#[test]
#[cfg_attr(miri, ignore = "MAX_BLOCK_SIZE sweep is impractical under miri")]
fn emit_size_predictors() {
    // Loop ranges trimmed for speed; full sweep covered by TestSizes in CI.
    let offsets = [10usize, 4000, 70_000];
    let mut tmp = vec![0u8; 16];
    let lengths: Vec<usize> = (4..16).chain((16..MAX_BLOCK_SIZE).step_by(257)).collect();
    for &offset in &offsets {
        for &length in &lengths {
            // emit_copy actual size
            let n = super::emit::emit_copy(&mut tmp, offset, length);
            let predicted = super::emit::emit_copy_size(offset, length);
            assert_eq!(
                n, predicted,
                "emit_copy_size(offset={offset}, length={length}): got {predicted}, want {n}"
            );
        }
    }
    // emit_repeat
    for length in 1..16 {
        let n = super::emit::emit_repeat(&mut tmp, length);
        let predicted = super::emit::emit_repeat_size(length);
        assert_eq!(
            n, predicted,
            "emit_repeat_size({length}): got {predicted}, want {n}"
        );
    }
    for length in (16..MAX_BLOCK_SIZE).step_by(257) {
        let n = super::emit::emit_repeat(&mut tmp, length);
        let predicted = super::emit::emit_repeat_size(length);
        assert_eq!(
            n, predicted,
            "emit_repeat_size({length}): got {predicted}, want {n}"
        );
    }
}

/// Try to locate `testdata/<name>` in the upstream Go repo.  Honours the
/// `MINLZ_TESTDATA` env override so CI can point at a different path.
/// Returns `None` if not found (tests then skip with an `eprintln`).
fn locate_testdata(name: &str) -> Option<Vec<u8>> {
    let candidates: Vec<std::path::PathBuf> = {
        let mut v = Vec::new();
        if let Ok(d) = std::env::var("MINLZ_TESTDATA") {
            v.push(std::path::PathBuf::from(d).join(name));
        }
        // crates/minlz/  -> minlz-rs/  -> minlz/ (Go repo root)
        let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        v.push(manifest.join("../../../testdata").join(name));
        v.push(manifest.join("../../testdata").join(name));
        v
    };
    for p in &candidates {
        if let Ok(b) = std::fs::read(p) {
            return Some(b);
        }
    }
    None
}

/// Ports the block-decode portion of `TestDecodeGoldenInput`
/// (`minlz_test.go:635`).  Reads the checked-in `Mark.Twain-Tom.Sawyer.txt.mzb`
/// and decodes against the plaintext.
#[test]
#[cfg_attr(
    miri,
    ignore = "filesystem I/O + 14 KiB decode is impractical under miri"
)]
fn decode_golden_mzb_block() {
    let Some(plain) = locate_testdata("Mark.Twain-Tom.Sawyer.txt") else {
        eprintln!("skip: testdata Mark.Twain-Tom.Sawyer.txt not found");
        return;
    };
    let Some(mzb) = locate_testdata("Mark.Twain-Tom.Sawyer.txt.mzb") else {
        eprintln!("skip: testdata Mark.Twain-Tom.Sawyer.txt.mzb not found");
        return;
    };
    let mut dec = Vec::new();
    decode(&mut dec, &mzb).expect("decode mzb");
    assert_eq!(dec.len(), plain.len());
    assert_eq!(&dec[..], &plain[..]);
}

/// Block round-trip across all levels on a realistic English-text input
/// (the Twain corpus).  This is the block-only subset of Go's
/// `TestRoundtrips` (`minlz_test.go:1477`).
#[test]
#[cfg_attr(miri, ignore = "14 KiB Twain × 3 levels is impractical under miri")]
fn roundtrip_twain_corpus() {
    let Some(plain) = locate_testdata("Mark.Twain-Tom.Sawyer.txt") else {
        eprintln!("skip: testdata Mark.Twain-Tom.Sawyer.txt not found");
        return;
    };
    for &level in &[Level::Fastest, Level::Balanced, Level::Smallest] {
        let mut enc = Vec::new();
        encode(&mut enc, &plain, level).unwrap();
        assert!(
            enc.len() < plain.len() * 4 / 5,
            "level {level:?}: ratio {} too poor",
            enc.len() as f64 / plain.len() as f64
        );
        let mut dec = Vec::new();
        decode(&mut dec, &enc).unwrap();
        assert_eq!(dec, plain, "level {level:?}");
    }
}

/// The Twain corpus repeated to n bytes, each copy XORed with its count, as Go's `expand`.
fn twain_expanded(n: usize) -> Option<Vec<u8>> {
    let src = locate_testdata("Mark.Twain-Tom.Sawyer.txt")?;
    let copies = src.iter().cycle().enumerate().take(n);
    Some(copies.map(|(i, &b)| b ^ (i / src.len()) as u8).collect())
}

/// Ports `TestEncodeBestTablesClean` (minio/minlz#119): the Smallest encoders return their
/// tables clean. `put_tables` zeroes only the slots of the block, and a slot left behind would
/// change the next block. The pools are per thread, so after an encode they hold its tables.
#[test]
#[cfg_attr(miri, ignore = "10 MiB tables and 1 MiB inputs too slow for miri")]
fn best_tables_clean() {
    use super::encode_l3::REHASH_MAX as R;
    use super::table_pool::{self, U64_18, U64_20};
    let Some(text) = twain_expanded(1 << 20) else {
        eprintln!("skip: testdata Mark.Twain-Tom.Sawyer.txt not found");
        return;
    };
    for n in [100, 512, 513, 4 << 10, 64 << 10, R, R + 1, 1 << 20] {
        for level in [Level::Smallest, Level::SmallestSimd] {
            encode(&mut Vec::new(), &text[text.len() - n..], level).unwrap();
            let l = U64_20.take().expect("the encoder returns the long table");
            let s = U64_18.take().expect("the encoder returns the short table");
            assert!(
                l.iter().chain(s.iter()).all(|&v| v == 0),
                "size {n} {level:?}: tables not clean"
            );
            table_pool::put(&U64_20, l);
            table_pool::put(&U64_18, s);
        }
    }
}

/// The Smallest tables also go back clean after blocks with a dictionary whose content setups C
/// and A put into them: `put_tables` clears the slots of the content and the block, or all of them
/// past `REHASH_MAX` bytes.
#[test]
#[cfg_attr(miri, ignore = "10 MiB tables")]
fn best_tables_clean_dict() {
    use super::encode_l3::REHASH_MAX as R;
    use super::table_pool::{self, U64_18, U64_20};
    use crate::dict::encode::{Setup, force_setup};
    let Some(text) = twain_expanded(1 << 20) else {
        eprintln!("skip: testdata Mark.Twain-Tom.Sawyer.txt not found");
        return;
    };
    let cs = 100 << 10;
    let d = crate::Dict::from_content(&text[..cs], Some(1000)).unwrap();
    for setup in [Setup::C, Setup::A] {
        let _g = force_setup(Some(setup));
        for n in [100, 64 << 10, R - cs, R - cs + 1] {
            d.encode(&mut Vec::new(), &text[cs..][..n], Level::Smallest, None)
                .unwrap();
            let l = U64_20.take().expect("the encoder returns the long table");
            let s = U64_18.take().expect("the encoder returns the short table");
            assert!(
                l.iter().chain(s.iter()).all(|&v| v == 0),
                "{setup:?}, size {n}: tables not clean"
            );
            table_pool::put(&U64_20, l);
            table_pool::put(&U64_18, s);
        }
    }
}

/// Ports `TestEncodeBetterLTableClean` (minio/minlz#119): Balanced returns the long table of
/// blocks up to 64 KiB clean, as in [`best_tables_clean`]. A slot left behind could point past
/// the end of the next block.
#[test]
#[cfg_attr(miri, ignore = "filesystem I/O + 64 KiB input too slow for miri")]
fn better_l_table_64k_clean() {
    use super::encode_l2::REHASH_MAX_64K;
    use super::table_pool::{self, U16_15};
    let Some(text) = twain_expanded(64 << 10) else {
        eprintln!("skip: testdata Mark.Twain-Tom.Sawyer.txt not found");
        return;
    };
    for n in [100, REHASH_MAX_64K, REHASH_MAX_64K + 1, 64 << 10] {
        encode(&mut Vec::new(), &text[text.len() - n..], Level::Balanced).unwrap();
        let t = U16_15.take().expect("the encoder returns the long table");
        assert!(t.iter().all(|&v| v == 0), "size {n}: long table not clean");
        table_pool::put(&U16_15, t);
    }
}

/// Ports the `copy1` sub-test of `TestEmitters` (`encode_test.go:108`).
/// Sweep every (offset, length) for Copy1 and parse the output back.
#[test]
#[cfg_attr(miri, ignore = "281K iterations too slow for miri")]
fn emitters_copy1() {
    let mut tmp = [0u8; 16];
    for off in 1..=1024usize {
        for l in 4..=273usize {
            let n = super::emit::emit_copy(&mut tmp, off, l);
            let bytes = &tmp[..n];
            // Tag in low 2 bits.
            assert_eq!(bytes[0] & 3, 0b01, "tag at off={off} len={l}");
            let mut length = ((bytes[0] >> 2) & 15) as usize;
            let offset = ((u16::from_le_bytes([bytes[0], bytes[1]]) >> 6) as usize) + 1;
            let consumed = if length == 15 {
                length = bytes[2] as usize + 18;
                3
            } else {
                length += 4;
                2
            };
            assert_eq!(length, l, "length parse at off={off} expected={l}");
            assert_eq!(offset, off, "offset parse at off={off} length={l}");
            assert_eq!(consumed, n, "byte count at off={off} length={l}");
        }
    }
}

/// Ports the `copy2-lits` sub-test of `TestEmitters` (`encode_test.go:195`).
/// 1-4 fused literals at every copy length 4..=11.
#[test]
#[cfg_attr(miri, ignore = "large offset sweep too slow for miri")]
fn emitters_copy2_lits() {
    let mut tmp = [0u8; 16];
    let mut lits: Vec<u8> = vec![1];
    while lits.len() <= 4 {
        for off in (super::format::MIN_COPY2_OFFSET..=super::format::MAX_COPY2_OFFSET).step_by(997)
        {
            for l in 4..=11usize {
                let n = super::emit::emit_copy_lits2(&mut tmp, &lits, off, l);
                let bytes = &tmp[..n];
                assert_eq!(bytes[0] & 3, 0b11, "tag");
                assert_eq!(bytes[0] & 4, 0, "copy3 bit set unexpectedly");
                let value = bytes[0] >> 3;
                let offset = (u16::from_le_bytes([bytes[1], bytes[2]]) as usize)
                    + super::format::MIN_COPY2_OFFSET;
                let lit_len = ((value & 3) as usize) + 1;
                let copy_len = ((value >> 2) as usize) + 4;
                assert_eq!(copy_len, l, "copy_len at off={off} l={l}");
                assert_eq!(offset, off, "offset at off={off} l={l}");
                assert_eq!(lit_len, lits.len());
                assert_eq!(n, 3 + lits.len());
                assert_eq!(&bytes[3..], &lits[..]);
            }
        }
        lits.push((lits.len() + 1) as u8);
    }
}

/// Ports the `copy3` sub-test of `TestEmitters` (`encode_test.go:358`).
/// Tests `emit_copy_lits3` / `emit_copy` for Copy3 range.
#[test]
#[cfg_attr(miri, ignore = "large length sweep too slow for miri")]
fn emitters_copy3() {
    let mut tmp = [0u8; 16];
    let mut lits: Vec<u8> = Vec::new();
    while lits.len() <= 3 {
        let mut off = super::format::MAX_COPY2_OFFSET + 1;
        while off <= super::format::MAX_COPY3_OFFSET {
            // Length sweep with geometric growth.
            let mut l = 4usize;
            while l <= 1 << 16 {
                let n = if !lits.is_empty() {
                    super::emit::emit_copy_lits3(&mut tmp, &lits, off, l)
                } else {
                    super::emit::emit_copy(&mut tmp, off, l)
                };
                let bytes = &tmp[..n];
                assert_eq!(
                    bytes[0] & 7,
                    super::format::TAG_COPY3,
                    "tag at off={off} l={l}"
                );
                let val = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                let length_field = ((val >> 5) & 63) as usize;
                let offset = ((val >> 11) as usize) + super::format::MIN_COPY3_OFFSET;
                let (length, consumed) = match length_field {
                    0..=60 => (length_field + 4, 4),
                    61 => (bytes[4] as usize + 64, 5),
                    62 => (u16::from_le_bytes([bytes[4], bytes[5]]) as usize + 64, 6),
                    63 => (
                        ((bytes[4] as usize)
                            | ((bytes[5] as usize) << 8)
                            | ((bytes[6] as usize) << 16))
                            + 64,
                        7,
                    ),
                    _ => panic!("bad length field"),
                };
                let nlits = ((val >> 3) & 3) as usize;
                assert_eq!(nlits, lits.len(), "lit count at off={off} l={l}");
                if nlits > 0 {
                    assert_eq!(&bytes[consumed..consumed + nlits], &lits[..]);
                }
                assert_eq!(length, l, "length at off={off} l={l}");
                assert_eq!(offset, off, "offset at off={off} l={l}");
                assert_eq!(consumed + nlits, n, "total bytes at off={off} l={l}");
                l = ((l as f64) * 1.5) as usize + 1;
            }
            off = off.saturating_mul(2);
            if off == 0 {
                break;
            }
        }
        lits.push((lits.len() + 1) as u8);
    }
}

/// Smoke test: decode every file in the cargo-fuzz seed corpus directory
/// (if present).  Equivalent to running `decode_arbitrary` for one
/// iteration per seed — must not panic or read OOB on any input, and SIMD
/// blocks must decode as the reference decoder does.
#[test]
#[cfg_attr(
    miri,
    ignore = "thousands of seeds — fuzz the focused miri_decoder test instead"
)]
fn decode_arbitrary_corpus_smoke() {
    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = manifest.join("fuzz/corpus/decode_arbitrary");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        eprintln!("skip: corpus not extracted at {}", dir.display());
        eprintln!("  see crates/minlz/fuzz/RUNBOOK.md §1 to populate it");
        return;
    };
    let mut count = 0usize;
    let mut buf = Vec::with_capacity(1 << 20);
    for ent in entries.flatten() {
        let Ok(bytes) = std::fs::read(ent.path()) else {
            continue;
        };
        buf.clear();
        // Any error is acceptable; a panic is not.
        let res = decode(&mut buf, &bytes);
        let simd = bytes.first() == Some(&0)
            && format::get_uvarint(&bytes[1..]).is_some_and(|(v, _)| v >= 1 << 24);
        if simd {
            let want = crate::reference::decode_simd_block(&bytes);
            assert_eq!(res.is_ok(), want.is_ok(), "{:?}", ent.path());
            assert!(want.is_err() || buf == want.unwrap(), "{:?}", ent.path());
        }
        count += 1;
    }
    eprintln!("decode_arbitrary_corpus_smoke: scanned {count} seeds");
    assert!(
        count > 0,
        "corpus directory exists but had no readable files"
    );
}

/// Smoke test: round-trip every file in the cargo-fuzz roundtrip seed
/// corpus at every level.  Validates the encoder doesn't produce
/// uncompiable / un-decodable output for any seed.
#[test]
#[cfg_attr(
    miri,
    ignore = "thousands of seeds — fuzz the focused miri_decoder test instead"
)]
fn roundtrip_corpus_smoke() {
    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = manifest.join("fuzz/corpus/roundtrip");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        eprintln!("skip: corpus not extracted at {}", dir.display());
        return;
    };
    let mut enc = Vec::new();
    let mut dec = Vec::new();
    let mut count = 0usize;
    for ent in entries.flatten() {
        let Ok(bytes) = std::fs::read(ent.path()) else {
            continue;
        };
        if bytes.len() > MAX_BLOCK_SIZE {
            continue;
        }
        for &level in &[
            Level::SuperFast,
            Level::Fastest,
            Level::Balanced,
            Level::Smallest,
        ] {
            enc.clear();
            encode(&mut enc, &bytes, level).expect("encode");
            dec.clear();
            decode(&mut dec, &enc).expect("decode");
            assert_eq!(dec, bytes, "level {level:?} seed {:?}", ent.path());
        }
        count += 1;
    }
    eprintln!("roundtrip_corpus_smoke: scanned {count} seeds across 4 levels");
    assert!(
        count > 0,
        "corpus directory exists but had no readable files"
    );
}

/// Focused miri target: exercise the decoder's unsafe paths on a small,
/// curated set of inputs that hits each tag class (literal, repeat,
/// copy1, copy2, copy2-fused, copy3) at least once.  Designed to run
/// fast enough under miri to give meaningful UB-detection coverage in
/// a few minutes.  Runs natively too — just much faster.
#[test]
fn miri_decoder_unsafe_paths() {
    // Round-trip each small input at L0 and L1 (exercises every encoder unsafe
    // load/store and every decoder tag class via emit_copy / emit_literal
    // / emit_repeat).
    let inputs: &[&[u8]] = &[
        // Empty + tiny.
        b"",
        b"a",
        b"ab",
        b"abcdefghijklmnop",            // 16 bytes — boundary of the LZ4 overshoot.
        b"abcdefghijklmnopq",           // 17 bytes — one past the boundary.
        // Repeated short pattern (exercises copy1 + small offsets).
        b"abcabcabcabcabcabcabcabcabcabc",
        // Mixed: prefix + RLE (exercises forward_copy_ptr — overlap path).
        b"prefix aaaaaaaaaaaaaaaa suffix",
        // Long-ish English (exercises copy2 + emit_literal extension).
        b"the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog.",
    ];
    // L0 and L1 alone exercise every encoder unsafe load/store; L2/L3 add
    // table-zeroing cost (esp. L3's 1.25M `u64`s) without new UB coverage.
    let levels: &[Level] = if cfg!(miri) {
        &[Level::SuperFast, Level::Fastest]
    } else {
        &[
            Level::SuperFast,
            Level::Fastest,
            Level::Balanced,
            Level::Smallest,
        ]
    };
    for &input in inputs {
        for &level in levels {
            let mut enc = Vec::new();
            encode(&mut enc, input, level).expect("encode");
            let mut dec = Vec::new();
            decode(&mut dec, &enc).expect("decode");
            assert_eq!(
                dec.as_slice(),
                input,
                "level {level:?} on {} bytes",
                input.len()
            );
        }
    }

    // Decode-only: known Go-asm fixtures that hit copy3 + extended-length
    // tag paths the round-trip alone can miss.
    let alpha = repeat_bytes(b"abcdefghijklmnopqrstuvwxyz", 1024);
    let enc = hex_decode("008008c86162636465666768696a6b6c6d6e6f707172737475767778797a7906f4b603");
    let mut dec = Vec::new();
    decode(&mut dec, &enc).expect("decode alpha fixture");
    assert_eq!(dec.len(), alpha.len());
    assert_eq!(&dec[..], &alpha[..]);
}

/// Tiny RNG — same as Go's `math/rand` would do for these test sizes is
/// not required; reproducibility is what we want.
struct Xor64(u64);
impl Xor64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x as u32
    }
}

/// An 8-byte marker at `p = 9` and at `q = p + MAX_COPY3_OFFSET + delta`.
/// The filler has a match every 128 bytes, so the L1 skip step stays small,
/// and a match that ends `gap` bytes before `q`, so the L1 search finds the
/// marker through candidate c0, c1 or c2 (gap 0, 1, 2).  Filler windows
/// whose hash collides with the marker's are scrubbed, so the table still
/// holds `p` when the search reaches `q`.  Extends Go's
/// `buildMaxOffsetBoundary` (minio/minlz#75), which places the match at gap 2.
fn max_offset_boundary_gap(seed: u64, delta: usize, gap: usize) -> Option<Vec<u8>> {
    use super::hash::hash6;
    use crate::block::format::MAX_COPY3_OFFSET as MAX;
    let p = 9;
    let q = p + MAX + delta;
    let n = q + 4096;
    let mut rng = Xor64::new(seed);
    let mut src: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
    for i in (2000..n - 128).step_by(128) {
        src.copy_within(i + 64 - 1000..i + 128 - 1000, i + 64);
    }
    src.copy_within(q - 1200 - gap..q - 1000 - gap, q - 200 - gap);
    if gap > 0 {
        src[q - gap] = src[q - gap - 1000] ^ 0xff;
    }
    // Keep the match at q from extending backwards.
    if src[q - 1] == src[p - 1] {
        src[q - 1] ^= 0x33;
        if gap == 0 {
            src[q - 1001] = src[q - 1];
        }
    }
    let marker = b"\xfeSeNtInL";
    src[p..p + 8].copy_from_slice(marker);
    src[q..q + 8].copy_from_slice(marker);

    let load = |s: &[u8], i: usize| u64::from_le_bytes(s[i..i + 8].try_into().unwrap());
    let h = hash6(load(&src, p), 15);
    let keep = |j: usize| (p..p + 8).contains(&j) || (q - 1210 - gap..q + 8).contains(&j);
    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..=n - 8 {
            if i == p || i == q || hash6(load(&src, i), 15) != h {
                continue;
            }
            let j = if keep(i + 5) { i } else { i + 5 };
            if keep(j) {
                return None;
            }
            src[j] ^= 0x5a;
            changed = true;
        }
    }
    Some(src)
}

/// L1 must not use a match more than `MAX_COPY3_OFFSET` back: the 21-bit
/// Copy3 offset field would wrap and produce a corrupt block.  Covers
/// offsets `MAX_COPY3_OFFSET + 0..=3` through each of the three search
/// candidates, which are matched at `s`, `s + 1` and `s + 2`.
#[test]
#[cfg_attr(miri, ignore = "2 MiB inputs are impractical under miri")]
fn l1_max_copy3_offset_boundary() {
    for gap in 0..3 {
        for delta in 0..4 {
            for seed in 0..4 {
                let src = max_offset_boundary_gap(seed, delta, gap).expect("filler collides");
                let levels: &[Level] = if seed == 0 {
                    &[Level::Fastest, Level::Balanced, Level::Smallest]
                } else {
                    &[Level::Fastest]
                };
                for &level in levels {
                    roundtrip_at(&src, level).unwrap_or_else(|e| {
                        panic!("gap={gap} delta={delta} seed={seed} {level:?}: {e}")
                    });
                }
            }
        }
    }
}

/// Ports `TestEncodeLongMatch` (`encode_test.go`): a block that is one long
/// match is not stored. Sizes cover the 64K and the general encoders.
#[test]
fn encode_long_match() {
    // Miri: smaller, but still one size for the 64 KiB encoders and one for the general ones.
    let sizes = if cfg!(miri) {
        [2000, 70000]
    } else {
        [60000, 1 << 20]
    };
    for size in sizes {
        let data = repeat_bytes(b"abcdefghij", size);
        // Miri also runs the SIMD parsers over 64 KiB here, as no other Miri test does.
        let simd: &[Level] = if cfg!(miri) && size > 64 << 10 {
            &[
                Level::SuperFastSimd,
                Level::FastestSimd,
                Level::BalancedSimd,
            ]
        } else {
            &[]
        };
        for &level in [
            Level::SuperFast,
            Level::Fastest,
            Level::Balanced,
            Level::Smallest,
        ]
        .iter()
        .chain(simd)
        {
            let mut comp = Vec::new();
            encode(&mut comp, &data, level).unwrap();
            assert!(
                comp.len() <= 1024,
                "level {level:?}, size {size}: not compressed, got {} bytes",
                comp.len()
            );
            let mut dec = Vec::new();
            decode(&mut dec, &comp).unwrap();
            assert!(dec == data, "level {level:?}, size {size}: decode mismatch");
        }
    }
}

/// Miri: the >64 KiB L0, L1 and L2 encoders, which are separate code from their 64 KiB versions, on
/// segments from 16 seeds that repeat a few KiB back, right after each other, or with a changed
/// byte (a repeat offset), and a last segment that repeats the first, over 64 KiB back.
/// encode_long_match's single match skips most of their loops, and Miri ignores
/// l1_max_copy3_offset_boundary. The SIMD parsers share their code with the 64 KiB
/// versions, which simd_encode_short runs. 27 s under Miri without L0, which adds 30%; each
/// SIMD level would add 17 s.
#[cfg(miri)]
#[test]
fn big_encoders_mixed_miri() {
    let seg = |seed: u64, n: usize| {
        let mut g = Xor64::new(seed);
        (0..n).map(move |_| g.next() as u8)
    };
    let mut rng = Xor64::new(9);
    let mut data: Vec<u8> = seg(1 << 40, 64).collect();
    while data.len() < 70_000 {
        let r = rng.next();
        let n = 4 + r as usize % 90;
        // A quarter of the segments are new.
        let seed = if r >> 8 & 3 == 0 {
            u64::from(r) << 8
        } else {
            u64::from(r >> 10 & 15)
        };
        let at = data.len();
        data.extend(seg(seed, n));
        if r >> 16 & 7 == 0 {
            data[at + n / 2] ^= 0x55;
        }
    }
    data.extend(seg(1 << 40, 64));
    for level in [Level::SuperFast, Level::Fastest, Level::Balanced] {
        roundtrip_at(&data, level).unwrap_or_else(|e| panic!("{level:?}: {e}"));
    }
}

/// Port of Go's `buildMaxOffsetBoundary`: a hash1/hash2 match at offset
/// `MAX_COPY3_OFFSET + delta` (minio/minlz#75). Random bytes come from
/// [`Xor64`], not Go's `math/rand`.
pub(super) fn build_max_offset_boundary(seed: u64, delta: usize) -> Option<Vec<u8>> {
    use super::format::MAX_COPY3_OFFSET as M;
    use super::hash::hash6;
    let load64 = |b: &[u8], i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let p = 9;
    let q = p + M + delta;
    let n = q + 4096;
    let mut rng = Xor64::new(seed);
    let mut src: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
    // Regular short matches keep nextEmit close, so the skip step stays small.
    for i in (2000..).step_by(128).take_while(|i| i + 128 < n) {
        src.copy_within(i + 64 - 1000..i + 128 - 1000, i + 64);
    }
    src.copy_within(q - 1202..q - 1002, q - 202);
    let marker = b"\xfeSeNtInL";
    src[p..p + 8].copy_from_slice(marker);
    src[q..q + 8].copy_from_slice(marker);
    src[q - 2] = src[q - 1002] ^ 0xff;
    src[q - 1] = src[p - 1] ^ 0xff;
    // Keep the marker's hash bucket holding p: scrub colliding filler windows.
    let hm = hash6(load64(&src, p), 15);
    let protected = |j: usize| (p..p + 8).contains(&j) || (q - 1210..q + 8).contains(&j);
    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..=n - 8 {
            if i == p || i == q || hash6(load64(&src, i), 15) != hm {
                continue;
            }
            let j = if protected(i + 5) { i } else { i + 5 };
            if protected(j) {
                return None;
            }
            src[j] ^= 0x5a;
            changed = true;
        }
    }
    Some(src)
}

/// Ports `TestMaxOffsetBoundary` (`encode_test.go`), with 3 seeds instead of
/// Go's 10 to keep debug test time down.
#[test]
#[cfg_attr(miri, ignore = "2 MiB inputs too slow for miri")]
fn max_offset_boundary() {
    for level in [
        Level::SuperFast,
        Level::Fastest,
        Level::Balanced,
        Level::Smallest,
    ] {
        for delta in 0..4 {
            for seed in 0..3 {
                let Some(src) = build_max_offset_boundary(seed, delta) else {
                    continue;
                };
                roundtrip_at(&src, level)
                    .unwrap_or_else(|e| panic!("level={level:?} delta={delta} seed={seed}: {e}"));
            }
        }
    }
}

/// A marker over zero filler and a 6-byte piece of it at offset k of a copy at
/// distance `MAX_COPY3_OFFSET + delta`, so that only L1's probe at s+k can find
/// the match: it must take it at delta 0 and reject it at delta 1
/// (minio/minlz#75). [`max_offset_boundary`]'s Xor64 inputs only reach the s+2
/// probe. The sizes are Go's (`-tags noasm`).
#[test]
#[cfg_attr(miri, ignore = "2 MiB inputs too slow for miri")]
fn max_offset_probes() {
    use super::format::MAX_COPY3_OFFSET as M;
    const X: usize = 1000;
    let mut rng = Xor64::new(7);
    let marker: Vec<u8> = (0..16).map(|_| rng.next() as u8 | 1).collect();
    let sizes = [55, 54, 53].map(|l1| [[l1, 63, 53], [57, 63, 53]]);
    for (k, sizes) in sizes.into_iter().enumerate() {
        for (delta, sizes) in sizes.into_iter().enumerate() {
            let what = format!("k {k} delta {delta}");
            let y = X + M + delta;
            let mut src = vec![0u8; y + 4096];
            src[X..X + 16].copy_from_slice(&marker);
            for (i, b) in src[y..y + 16].iter_mut().enumerate() {
                *b = marker[i] ^ if (k..k + 6).contains(&i) { 0 } else { 0x80 };
            }
            for (level, want) in [Level::Fastest, Level::Balanced, Level::Smallest]
                .into_iter()
                .zip(sizes)
            {
                let mut enc = Vec::new();
                encode(&mut enc, &src, level).unwrap();
                let mut dec = Vec::new();
                decode(&mut dec, &enc).unwrap_or_else(|e| panic!("{level:?} {what}: {e}"));
                assert!(dec == src, "{level:?} {what}: roundtrip mismatch");
                assert_eq!(enc.len(), want, "{level:?} {what}");
            }
        }
    }
}

/// [`max_offset_probes`] for SuperFast, whose probes compare 8 bytes: a copy
/// at distance `MAX_COPY3_OFFSET + delta` that only the probe at s+k finds
/// (k 0..3), or the probe right after a copy that ends at it (k 3). The sizes
/// are Go's (`-tags noasm`).
#[test]
#[cfg_attr(miri, ignore = "2 MiB inputs too slow for miri")]
fn l0_max_offset_probes() {
    use super::format::MAX_COPY3_OFFSET as M;
    const X: usize = 1000;
    let mut rng = Xor64::new(7);
    let marker: Vec<u8> = (0..24).map(|_| rng.next() as u8 | 1).collect();
    let tail: Vec<u8> = (0..16).map(|_| rng.next() as u8 | 1).collect();
    for (k, sizes) in [[68, 72], [67, 72], [66, 72], [101, 98]]
        .into_iter()
        .enumerate()
    {
        for (delta, want) in sizes.into_iter().enumerate() {
            let y = X + M + delta;
            let mut src = vec![0u8; y + 4096];
            src[X..X + 24].copy_from_slice(&marker);
            let at = if k == 3 {
                src[X + 100..X + 116].copy_from_slice(&tail);
                src[y - 16..y].copy_from_slice(&tail);
                0
            } else {
                k
            };
            for (i, b) in src[y..y + 24].iter_mut().enumerate() {
                *b = marker[i] ^ if (at..at + 8).contains(&i) { 0 } else { 0x80 };
            }
            let mut enc = Vec::new();
            encode(&mut enc, &src, Level::SuperFast).unwrap();
            let mut dec = Vec::new();
            decode(&mut dec, &enc).unwrap_or_else(|e| panic!("k {k} delta {delta}: {e}"));
            assert!(dec == src, "k {k} delta {delta}: roundtrip mismatch");
            assert_eq!(enc.len(), want, "k {k} delta {delta}");
        }
    }
}

/// Input with matches at the lengths and offsets where the encodings change
/// size, repeated offsets, and copies of the block start. A Go copy of it made
/// [`encode_matches_go`]'s golden values.
fn border_mix(seed: u64, n: usize) -> Vec<u8> {
    const LENS: [usize; 16] = [
        3, 4, 5, 11, 12, 18, 19, 20, 29, 30, 31, 64, 65, 66, 285, 286,
    ];
    const OFFS: [usize; 6] = [8, 64, 1024, 1100, 70000, 3 << 20];
    const RUNS: [usize; 3] = [4, 30, 300];
    let mut rng = Xor64::new(seed);
    let alpha = 2 + rng.next() as usize % 255;
    let mut b = Vec::with_capacity(n + 300);
    let mut last = 1;
    while b.len() < n {
        let r = rng.next() as usize;
        if b.is_empty() || r.is_multiple_of(3) {
            for _ in 0..1 + (r >> 2) % RUNS[(r >> 10) % 3] {
                b.push((rng.next() as usize % alpha) as u8);
            }
            continue;
        }
        let mut off = 1 + (r >> 8) % OFFS[(r >> 6) % OFFS.len()].min(b.len());
        match (r >> 12) % 8 {
            0 => off = b.len(),
            1 | 2 => off = last,
            _ => {}
        }
        last = off;
        for _ in 0..LENS[(r >> 2) % LENS.len()] {
            b.push(b[b.len() - off]);
        }
    }
    b.truncate(n);
    b
}

/// Pins L0-L3 and Ultra output to Go's (`-tags noasm`). The L3 border re-matching
/// (minio/minlz#53) and candidate checks change the parse but not its
/// validity, so only exact output catches a drift. Each row: seed, size and
/// XXH3 of the input, then size and XXH3 of the L0, L1, L2, L3 and Ultra blocks.
/// The L0 and Ultra columns are `simdgo enc -level -1` and `-level 8` of the same
/// inputs (`_helpers/simdgo` built with `-tags noasm`; Ultra from Go e97bd7a, where
/// the default build writes the same).
#[test]
#[cfg_attr(miri, ignore = "L3 on 100 KB inputs too slow for miri")]
fn encode_matches_go() {
    type Golden = [(usize, u64); 5];
    let check = |what: &str, src: &[u8], want: Golden| {
        let levels = [
            Level::SuperFast,
            Level::Fastest,
            Level::Balanced,
            Level::Smallest,
            Level::Ultra,
        ];
        for (level, want) in levels.into_iter().zip(want) {
            let mut enc = Vec::new();
            encode(&mut enc, src, level).unwrap();
            assert_eq!(
                (enc.len(), crate::xxh3::hash(&enc)),
                want,
                "{what} {level:?}"
            );
        }
    };
    #[rustfmt::skip]
    let rows: [(u64, usize, u64, Golden); 6] = [
        (1, 3000, 0x697d_1b8e_435e_602f,
         [(2100, 0xe5e2_4e27_04e5_892b), (1900, 0x516e_5924_8f03_2488),
          (1841, 0xf45e_d3fc_1105_4f51), (1838, 0x2d1c_3b3d_381c_b9b6),
          (1821, 0xd4c6_cf8c_47d0_0dea)]),
        (2, 5000, 0x9219_c182_3284_54e8,
         [(2987, 0xe70b_e55a_b5d4_795d), (2459, 0xe322_ab1c_ca55_f457),
          (2369, 0x4b0e_0a37_6c02_5342), (2348, 0x69b1_5c20_9c4b_be16),
          (2343, 0x27dc_2409_bf36_9726)]),
        (4, 9000, 0xe50b_16b4_a15a_70c6,
         [(5594, 0xe9fb_3b57_3b02_986b), (4932, 0x58ee_ec80_2766_c5e6),
          (4800, 0xff67_6f4c_aaab_91ac), (4731, 0x23a2_4a19_43a7_caa6),
          (4702, 0xe098_12d0_7875_cfba)]),
        (1102, 5000, 0x679b_ade3_4ce4_fadd,
         [(1780, 0xd28f_7747_3d6e_117f), (1657, 0x2008_3de1_0682_12b3),
          (1669, 0x2821_9ec3_57f5_b8de), (1621, 0x1c3d_2075_8d4a_0676),
          (1604, 0x38b6_e02b_f9e7_0c84)]),
        (0, 100_000, 0xd6d6_510d_1e34_5737,
         [(44093, 0x326f_2c96_acf0_264c), (41032, 0x892a_20fc_9488_d471),
          (40848, 0x78ae_eb66_eba1_edca), (39780, 0xf00d_14d4_3ed2_37b9),
          (39464, 0xa7f5_e6df_4ff2_4077)]),
        (3, 100_000, 0x9cc4_f824_4875_c653,
         [(41217, 0x3ec6_24f2_e7f3_d23d), (38375, 0x5e85_d7dc_d338_9385),
          (38132, 0x7a01_abdb_dd60_ac49), (37032, 0x9984_13ca_707d_1411),
          (36755, 0x131a_5395_6e37_2188)]),
    ];
    for (seed, n, src_hash, want) in rows {
        let src = border_mix(seed, n);
        assert_eq!(
            crate::xxh3::hash(&src),
            src_hash,
            "border_mix({seed}) differs from Go's"
        );
        check(&format!("border_mix({seed}, {n})"), &src, want);
    }
    if let Some(twain) = locate_testdata("Mark.Twain-Tom.Sawyer.txt") {
        let want = [
            (14170, 0x465a_b3f8_2fba_3339),
            (10337, 0xdeaf_18b8_501d_3beb),
            (9301, 0x7c75_f53d_b2a8_7f17),
            (8874, 0x0d8f_7ffb_1d66_e78c),
            (8623, 0x8010_fdf6_f78f_5b69),
        ];
        check("twain", &twain, want);
    }
}

/// `lits` random bytes, a copy of the `copy` bytes 100 back, `zeros` zeros and `tail` random
/// bytes.
fn literal_border_input(lits: usize, copy: usize, zeros: usize, tail: usize) -> Vec<u8> {
    let mut rng = Xor64::new(0);
    let mut v: Vec<u8> = (0..lits).map(|_| (rng.next() >> 24) as u8).collect();
    for _ in 0..copy {
        v.push(v[v.len() - 100]);
    }
    v.extend(std::iter::repeat_n(0, zeros));
    v.extend((0..tail).map(|_| (rng.next() >> 24) as u8));
    v
}

/// Pins L3 output where it depends on the header size of 285 and 65565 literals, which
/// `emit_literal_size_n` overestimated by a byte before Go 3598d19: a 5-byte copy after 285
/// literals, and literal tails that fit the size limit only with the right header. Each row:
/// the input's arguments, then size and XXH3 of the input and of Go's L3 block (same with
/// `-tags noasm`).
#[test]
#[cfg_attr(miri, ignore = "L3 fills 10 MiB of tables per block")]
fn l3_literal_header_estimate_matches_go() {
    #[rustfmt::skip]
    let rows = [
        ((285, 5, 64, 0), (354, 0x8519_2dec_546f_13a8), (297, 0x0a13_ead7_8cd9_5df0)),
        ((1, 0, 10, 285), (296, 0xeaab_4a47_16a8_42b3), (294, 0xdff9_afe2_8793_3349)),
        ((1, 0, 11, 65565), (65577, 0xbed7_bb0c_8ed5_fde6), (65576, 0x75b5_3020_df08_64d9)),
    ];
    for ((lits, copy, zeros, tail), src_want, want) in rows {
        let src = literal_border_input(lits, copy, zeros, tail);
        let what = format!("literal_border_input({lits}, {copy}, {zeros}, {tail})");
        assert_eq!((src.len(), crate::xxh3::hash(&src)), src_want, "{what}");
        let mut enc = Vec::new();
        encode(&mut enc, &src, Level::Smallest).unwrap();
        assert_eq!((enc.len(), crate::xxh3::hash(&enc)), want, "{what}");
    }
}

/// Size of the shortest header that can encode a literal (or repeat) of n
/// bytes. Port of Go's `literalHeaderLen`.
fn literal_header_len(n: usize) -> usize {
    match n {
        ..=29 => 1,
        30..=0x11d => 2,
        0x11e..=0x1001d => 3,
        _ => 4,
    }
}

/// Calls `f(header_len, length, repeat)` for every literal and repeat tag in
/// a block body. Port of Go's `walkLiteralHeaders`.
fn walk_literal_headers(b: &[u8], mut f: impl FnMut(usize, usize, bool)) {
    let mut s = 0;
    while s < b.len() {
        let tag = b[s];
        match tag & 3 {
            0 => {
                let (hdr, length) = match tag >> 3 {
                    x @ 0..29 => (1, x as usize + 1),
                    29 => (2, 30 + b[s + 1] as usize),
                    30 => (3, 30 + (b[s + 1] as usize | (b[s + 2] as usize) << 8)),
                    _ => (
                        4,
                        30 + (b[s + 1] as usize
                            | (b[s + 2] as usize) << 8
                            | (b[s + 3] as usize) << 16),
                    ),
                };
                let repeat = tag & 4 != 0;
                f(hdr, length, repeat);
                s += hdr;
                if !repeat {
                    s += length;
                }
            }
            1 => s += if (tag >> 2) & 15 == 15 { 3 } else { 2 },
            2 => {
                s += match tag >> 2 {
                    61 => 4,
                    62 => 5,
                    63 => 6,
                    _ => 3,
                }
            }
            _ => {
                let lits = (tag >> 3) as usize & 3;
                if tag & 4 == 0 {
                    // Copy2 with 1-4 fused literals.
                    s += 3 + lits + 1;
                    continue;
                }
                s += 4 + lits;
                s += match (tag >> 5) as usize | ((b[s - lits - 3] & 7) as usize) << 3 {
                    61 => 1,
                    62 => 2,
                    63 => 3,
                    _ => 0,
                };
            }
        }
    }
    assert_eq!(
        s,
        b.len(),
        "token walk ended at {s}, block is {} bytes",
        b.len()
    );
}

/// Ports `TestEncodeLiteralHeaderMinimal` (`encode_test.go`, minio/minlz#79):
/// every encoder writes literals with the shortest header, in every size
/// class. Go's `MaxBlockSize` row (non-short only) is left out.
#[test]
#[cfg_attr(miri, ignore = "multi-MiB inputs too slow for miri")]
fn encode_literal_header_minimal() {
    let mut rng = Xor64::new(1);
    for n in [1000, 4000, 16000, 60000, 500_000, 2_000_000] {
        // Keep the incompressible run small enough that every level still
        // compresses the block.
        let lit_lens = [
            29,
            30,
            285,
            286,
            287,
            n / 4,
            30 + 0xffff,
            31 + 0xffff,
            70000,
        ];
        for lit_len in lit_lens.into_iter().filter(|&l| l <= n / 4) {
            // Compressible filler around one run of random bytes.
            let mut src: Vec<u8> = b"minlz literal headers "
                .iter()
                .copied()
                .cycle()
                .take(n)
                .collect();
            let start = (n - lit_len) / 2;
            src[start..start + lit_len]
                .iter_mut()
                .for_each(|b| *b = rng.next() as u8);
            for level in [
                Level::SuperFast,
                Level::Fastest,
                Level::Balanced,
                Level::Smallest,
            ] {
                let what = format!("n={n} litLen={lit_len} level={level:?}");
                let mut enc = Vec::new();
                encode(&mut enc, &src, level).unwrap();
                let Ok(Header::Classic { body, .. }) = parse_header(&enc) else {
                    panic!("{what}: block was not compressed");
                };
                let mut longest = 0;
                walk_literal_headers(body, |hdr, length, repeat| {
                    if !repeat {
                        longest = longest.max(length);
                    }
                    let want = literal_header_len(length);
                    assert_eq!(hdr, want, "{what}: repeat={repeat} length {length}");
                });
                assert!(
                    longest + 16 >= lit_len,
                    "{what}: longest literal is {longest} bytes; test input is not doing its job"
                );
            }
        }
    }
}

/// Ports `TestEncodeRandomStored` (`encode_test.go`): every level stores
/// random input as an uncompressed block.
#[test]
#[cfg_attr(miri, ignore = "MiB inputs too slow for miri")]
fn encode_random_stored() {
    let mut rng = Xor64::new(0);
    for size in [100, 1000, 10000, 100_000, 1_000_000] {
        let src: Vec<u8> = (0..size).map(|_| rng.next() as u8).collect();
        let mut want = Vec::new();
        encode_uncompressed(&mut want, &src);
        for level in [
            Level::SuperFast,
            Level::Fastest,
            Level::Balanced,
            Level::Smallest,
            Level::Ultra,
        ] {
            let mut got = Vec::new();
            encode(&mut got, &src, level).unwrap();
            assert!(
                got == want,
                "{size}/{level:?}: encoded to {} bytes, want a {} byte stored block",
                got.len(),
                want.len()
            );
        }
    }
}

/// The classic levels round-trip at the sizes where their encoders change: the shortest
/// compressed block, the limit of the 64 KiB encoders, and past the copy3 offset limit, where
/// the end of the input repeats its start.
#[test]
#[cfg_attr(miri, ignore = "3 MiB inputs too slow for miri")]
fn classic_edge_sizes() {
    let mut rng = Xor64::new(5);
    for n in [15, 16, 17, 33, 34, 35, 65535, 65536, 65537, 3 << 20] {
        let noise: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
        let mut far = noise.clone();
        far.copy_within(..n / 4, n - n / 4);
        let inputs = [
            repeat_bytes(&noise[..n.min(100)], n),
            vec![0; n],
            noise,
            far,
        ];
        for (i, src) in inputs.iter().enumerate() {
            for level in [
                Level::SuperFast,
                Level::Fastest,
                Level::Balanced,
                Level::Smallest,
            ] {
                roundtrip_at(src, level)
                    .unwrap_or_else(|e| panic!("{level:?} n={n} input {i}: {e}"));
            }
        }
    }
}

/// Port of Go's `mixedRuns`: `total` bytes of alternating incompressible and
/// compressible runs of `run_len` each, from [`Xor64`].
fn mixed_runs(rng: &mut Xor64, total: usize, run_len: usize) -> Vec<u8> {
    const WORDS: [&[u8]; 6] = [
        b"lorem",
        b"ipsum",
        b"dolor",
        b"sit",
        b"amet",
        b"consectetur",
    ];
    let mut out = Vec::with_capacity(total + 2 * run_len);
    while out.len() < total {
        out.extend((0..run_len).map(|_| rng.next() as u8));
        let start = out.len();
        while out.len() - start < run_len {
            out.extend_from_slice(WORDS[rng.next() as usize % WORDS.len()]);
            out.push(b' ');
        }
        out.truncate(start + run_len);
    }
    out.truncate(total);
    out
}

/// Golden version of Go's `TestBetterSkipClampMatchesAsm`: Balanced above
/// 64 KiB clamps its adaptive skip at 100 (minio/minlz#61), so its output on
/// long noise runs matches Go's (`-tags noasm`) byte for byte. Without the
/// clamp the skip strides past the start of the next text run.
#[test]
#[cfg_attr(miri, ignore = "4 MiB inputs too slow for miri")]
fn better_skip_clamp_golden() {
    // (run length, Go output size, XXH3 of Go output)
    let golden = [
        (64 << 10, 2_430_986, 0x7314_5a0e_28bc_91cb_u64),
        (256 << 10, 2_430_468, 0x29ff_9690_6550_4525),
    ];
    for (run_len, want_len, want_hash) in golden {
        let src = mixed_runs(&mut Xor64::new(1), 4 << 20, run_len);
        let mut got = Vec::new();
        encode(&mut got, &src, Level::Balanced).unwrap();
        assert_eq!(got.len(), want_len, "run length {run_len}");
        assert_eq!(crate::xxh3::hash(&got), want_hash, "run length {run_len}");
    }
}

/// Adds the seeds Go's `FuzzDecodeBlock` and `FuzzEncodingBlocks` build in code, see
/// [`crate::fuzz_seeds`].
#[test]
#[ignore = "writes fuzz/corpus, see fuzz/RUNBOOK.md §1"]
fn write_fuzz_seeds() {
    let offsets = [1, 3, 16, 17, 63, 64, 65, 4096, 65536];
    let blocks = offsets
        .into_iter()
        .flat_map(|o| [127, 128, 4096].map(|l| overlap_tail_block(o, l, 0).0));
    crate::fuzz_seeds::save("decode_arbitrary", blocks);
    let inputs = (1..=2).filter_map(|delta| build_max_offset_boundary(0, delta));
    crate::fuzz_seeds::save("roundtrip", inputs);
}

/// Ports `TestDecodeOverlapTail` (`decode_test.go`): copy-width boundaries.
/// Go's check for writes outside the destination has no counterpart, as
/// `decode` owns its `Vec`.
#[test]
#[cfg_attr(miri, ignore = "thousands of decodes too slow for miri")]
fn decode_overlap_tail() {
    let offsets = [
        1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 1023, 1024,
        4095, 4096, 65535, 65536, 65537,
    ];
    let lengths = [
        4, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024, 4096,
    ];
    let mut got = Vec::new();
    for offset in offsets {
        for length in lengths.into_iter().chain([7 * offset + 1, 7 * offset + 3]) {
            for trailing in [0, 1, 32] {
                let what = format!("offset{offset}/length{length}/trailing{trailing}");
                let (encoded, want) = overlap_tail_block(offset, length, trailing);
                decode(&mut got, &encoded).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(got == want, "{what}");
            }
        }
    }
}

/// Ports `TestDecodeOverlapTailCorrupt` (`decode_test.go`): length mismatches
/// and truncated matches.
#[test]
fn decode_overlap_tail_corrupt() {
    let mut dec = Vec::new();
    // Miri: 65536 builds and decodes 512 KiB five times; 2048 is a copy2 as well.
    let copy2 = if cfg!(miri) { 2048 } else { 65536 };
    for offset in [1, 3, 15, 16, 17, 63, 64, 65, 1024, copy2] {
        let (encoded, want) = overlap_tail_block(offset, 7 * offset + 1, 0);
        let (_, header) = format::get_uvarint(&encoded[1..]).unwrap();
        for dlen in [want.len() - 1, want.len() + 1] {
            let mut bad = vec![0];
            format::put_uvarint(&mut bad, dlen as u64);
            bad.extend_from_slice(&encoded[1 + header..]);
            let res = decode(&mut dec, &bad);
            assert!(
                matches!(res, Err(Error::Corrupt(_))),
                "offset={offset} dlen={dlen}"
            );
        }
        for cut in 1..=3 {
            let res = decode(&mut dec, &encoded[..encoded.len() - cut]);
            assert!(
                matches!(res, Err(Error::Corrupt(_))),
                "offset={offset} cut={cut}"
            );
        }
    }
}

/// Ports `TestDecodeOverlapTailLarge` (`decode_test.go`): overlapping copies
/// at the maximum block size.
#[test]
#[cfg_attr(miri, ignore = "8 MiB decodes too slow for miri")]
fn decode_overlap_tail_large() {
    let mut got = Vec::new();
    for offset in [1, 3, 16, 17, 63, 64, 65, 4096, 65536] {
        let (encoded, want) = overlap_tail_block(offset, MAX_BLOCK_SIZE - offset - 64, 0);
        decode(&mut got, &encoded).unwrap_or_else(|e| panic!("offset={offset}: {e}"));
        assert!(got == want, "offset={offset}");
    }
}

/// Text, LE counters for delta literals, and noise with repeats, each over and under 64 KiB.
fn mixed_inputs() -> Vec<Vec<u8>> {
    let mut rng = Xor64::new(7);
    let counters: Vec<u8> = (0..30_000u32).flat_map(|i| (i * 3).to_le_bytes()).collect();
    let mut noisy = Vec::new();
    while noisy.len() < 100_000 {
        let k = rng.next() as usize % 40 + 1;
        if rng.next().is_multiple_of(3) && noisy.len() > 1000 {
            let o = rng.next() as usize % 1000 + 1;
            for _ in 0..k {
                noisy.push(noisy[noisy.len() - o]);
            }
        } else {
            noisy.extend((0..k).map(|_| rng.next() as u8 & 0x3f));
        }
    }
    let mut v = vec![pangram_x(3000), counters, noisy];
    v.extend(v.clone().iter().map(|b| b[..20_000].to_vec()));
    v
}

const ALL_LEVELS: [Level; 13] = [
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

/// Streams reuse the buffer of [`encode_chunk_body`] without zeroing it, so a dirty buffer must
/// give the same chunk body as a fresh one.
#[test]
#[cfg_attr(miri, ignore = "encodes 360 KiB at every level")]
fn encode_chunk_body_reuses_dirty_buffer() {
    let inputs = mixed_inputs();
    for level in ALL_LEVELS {
        let mut dirty = vec![0xa5; 7];
        for (i, src) in inputs.iter().enumerate() {
            let mut fresh = Vec::new();
            let n = encode_chunk_body(&mut fresh, 7, src, level, &EncodeOptions::new()).unwrap();
            dirty.iter_mut().for_each(|b| *b = !*b);
            let m = encode_chunk_body(&mut dirty, 7, src, level, &EncodeOptions::new()).unwrap();
            assert_eq!(fresh[7..7 + n], dirty[7..7 + m], "{level:?} input {i}");
            if n == 0 {
                continue;
            }
            let mut dec = Vec::new();
            if level.is_simd() {
                let mut blk = vec![0];
                blk.extend_from_slice(&fresh[7..7 + n]);
                decode(&mut dec, &blk).unwrap();
            } else {
                decode_chunk_body_into(&mut dec, 0, &fresh[7..7 + n]).unwrap();
            }
            assert!(dec == *src, "{level:?} input {i}: round trip");
        }
    }
}

/// `decode_chunk_body_to` decodes to a slice of the decoded size as `decode_chunk_body_into`
/// does to a `Vec`, and fails alike on bodies cut short.
#[test]
fn decode_chunk_body_to_slice() {
    let src: Vec<u8> = (0..3000).map(|i| (i / 7 % 11) as u8).collect();
    let mut body = Vec::new();
    let n = encode_chunk_body(&mut body, 0, &src, Level::Balanced, &EncodeOptions::new()).unwrap();
    assert!(n > 0);
    for cut in [n, n - 1, n / 2] {
        let b = &body[..cut];
        let mut v = vec![0xa5; 5];
        let want = decode_chunk_body_into(&mut v, 5, b).map(|k| v[5..5 + k].to_vec());
        let mut out = vec![0xa5; src.len()];
        let got = decode_chunk_body_to(&mut out, b).map(|()| out);
        assert_eq!(got, want, "cut {cut}");
        assert_eq!(cut == n, got.is_ok_and(|g| g == src), "cut {cut}");
    }
}

/// Regression: the L1 encoders guarded the literal-then-copy emit with
/// `d + (s - next_emit) > dst_limit` after `s` had been extended to the end
/// of the match, so the match length was counted as literals.  When the
/// first match ran to near the end of the input the guard tripped and the
/// block was stored uncompressed.  Go's `encode_l1.go` guards with the
/// literals alone.  Covers `encode_block_64k` (64 KiB) and
/// `encode_block_big` (200 KiB), with fragments on both sides of
/// `MIN_COPY2_OFFSET`.
#[test]
#[cfg_attr(miri, ignore = "64 KiB and 200 KiB inputs are impractical under miri")]
fn l1_repeated_fragment_compresses() {
    let mut rng = Xor64::new(0x5eed);
    for &size in &[64 << 10, 200 << 10] {
        for &frag_len in &[16usize, 63, 64, 251, 4096] {
            let frag: Vec<u8> = (0..frag_len).map(|_| rng.next() as u8).collect();
            let src = repeat_bytes(&frag, size);
            let mut enc = Vec::new();
            encode(&mut enc, &src, Level::Fastest).unwrap();
            assert!(
                enc.len() < src.len() / 10,
                "size={size} frag_len={frag_len}: got {} encoded bytes",
                enc.len()
            );
            let mut dec = Vec::new();
            decode(&mut dec, &enc).unwrap();
            assert!(dec == src, "size={size} frag_len={frag_len}: mismatch");
        }
    }
}

/// `k` segments of random bytes and `[a; 4]`, then 400 random bytes and `t`
/// bytes of `k + 1` (Go's `bestEndInput`). The first segment has `first`
/// random bytes, the others 400. Each segment costs L3 a 3-byte literal header
/// and a repeat, a byte more than the segment, so the output overtakes the
/// input.
fn l3_overflow_input(k: usize, t: usize, first: usize) -> Vec<u8> {
    let mut rng = Xor64::new(0);
    let mut rnd = |avoid: u8| loop {
        let b = (rng.next() >> 24) as u8;
        if b != avoid && b != avoid.wrapping_add(1) {
            return b;
        }
    };
    let mut v = Vec::new();
    for a in 1..=k as u8 {
        let n = if a == 1 { first } else { 400 };
        v.extend((0..n).map(|_| rnd(a)));
        v.extend_from_slice(&[a; 4]);
    }
    let last = k as u8 + 1;
    v.extend((0..400).map(|_| rnd(last)));
    v.extend(std::iter::repeat_n(last, t));
    v
}

/// Ports `TestEncodeBestEnd` (Go 024f459) with its `-short` grid. Regression:
/// L3 (like Go's `encodeBlockBest`) checks its size limit before it writes a
/// literal header and a repeat, so its last emission ended up to 9 bytes past
/// `max_encoded_len`: heap corruption, and a truncated block from `encode`.
#[test]
#[cfg_attr(miri, ignore = "450 L3 inputs of 12-25 KB are impractical under miri")]
#[cfg_attr(target_arch = "wasm32", ignore = "uses MtWriter threads")]
fn l3_last_emission_stays_in_bounds() {
    use crate::stream::Reader;
    use std::io::Read;
    for k in (30..=60).step_by(3) {
        for t in 30..=70 {
            let src = l3_overflow_input(k, t, 400);
            let max = max_encoded_len(src.len()).unwrap();
            let mut enc = Vec::new();
            encode(&mut enc, &src, Level::Smallest).unwrap();
            assert!(enc.len() <= max, "k={k} t={t}: {} > {max}", enc.len());
            let mut out = Vec::new();
            decode(&mut out, &enc).unwrap();
            assert!(out == src, "k={k} t={t}");
            let mut tried = Vec::new();
            if try_encode(&mut tried, &src, Level::Smallest).unwrap() {
                decode(&mut out, &tried).unwrap();
                assert!(out == src, "try_encode k={k} t={t}");
            }
            let mut body = vec![0xaa; max + 64];
            body.truncate(max);
            let n = encode_chunk_body(&mut body, 0, &src, Level::Smallest, &EncodeOptions::new())
                .unwrap();
            assert!(n < src.len(), "k={k} t={t}");
            // SAFETY: `body` holds `max + 64` initialized bytes, and `encode_chunk_body`
            // only grows its length to `max + ENCODE_SLACK`, within that capacity.
            let tail = unsafe { std::slice::from_raw_parts(body.as_ptr().add(body.len()), 8) };
            assert_eq!(tail, [0xaa; 8], "chunk body overflow k={k} t={t}");
        }
    }
    // Blocks of the stream block size, whose output ends past and just inside the Writer's dst.
    // The streams are Go 6009986's.
    for (k, t, first, want) in [
        (161, 166, 326, (65561, 0x50e4_0c46_9cc2_5c79)),
        (161, 167, 325, (65561, 0x93e4_bb14_4301_9a5b)),
    ] {
        let src = l3_overflow_input(k, t, first);
        for s in smallest_streams(&src, src.len()) {
            assert_eq!((s.len(), crate::xxh3::hash(&s)), want, "k={k} t={t}");
            let mut dec = Vec::new();
            Reader::new(&s[..]).read_to_end(&mut dec).unwrap();
            assert!(dec == src, "k={k} t={t}: round trip");
        }
    }
}

/// Go 024f459 emits L3's last emission through a scratch buffer and stores a block that doesn't
/// fit `dst`, and its Writer stores blocks that don't shrink; Rust writes into [`ENCODE_SLACK`]
/// and drops a block past `max_encoded_len` instead. Pins the block and streams of an input whose
/// last emission ends a byte past `max_encoded_len` to Go 6009986's (the same with `-tags
/// noasm`). With 64 KiB blocks it is a stream's last, short block, whose Go `dst` has room.
#[test]
#[cfg_attr(miri, ignore = "L3 fills 10 MiB of tables per block")]
#[cfg_attr(target_arch = "wasm32", ignore = "uses MtWriter threads")]
fn l3_overflow_matches_go() {
    let sum = |b: &[u8]| (b.len(), crate::xxh3::hash(b));
    let src = l3_overflow_input(45, 50, 400);
    assert_eq!(sum(&src), (18630, 0x0c1d_0932_851f_0c50));
    let mut enc = Vec::new();
    encode(&mut enc, &src, Level::Smallest).unwrap();
    assert_eq!(sum(&enc), (18632, 0x411e_e327_1309_d717));
    for (bs, want) in [
        (4 << 10, (18649, 0x49e3_5464_7d7e_7477)),
        (64 << 10, (18655, 0x33d7_b941_668b_5be0)),
    ] {
        let [st, mt] = smallest_streams(&src, bs);
        assert_eq!(sum(&st), want, "Writer, block size {bs}");
        assert_eq!(sum(&mt), want, "MtWriter, block size {bs}");
    }
}

/// `src` written at [`Level::Smallest`] in `bs`-byte blocks by the `Writer`, and by
/// `MtWriter::encode_buffer` (Go's `EncodeBuffer`) with concurrency 2.
fn smallest_streams(src: &[u8], bs: usize) -> [Vec<u8>; 2] {
    use crate::stream::{MtWriterBuilder, WriterBuilder};
    use std::io::Write;
    let mut st = WriterBuilder::new()
        .block_size(bs)
        .level(Level::Smallest)
        .build(Vec::new())
        .unwrap();
    st.write_all(src).unwrap();
    let mut mt = MtWriterBuilder::new()
        .block_size(bs)
        .level(Level::Smallest)
        .concurrency(2)
        .build(Vec::new())
        .unwrap();
    mt.encode_buffer(src).unwrap();
    [st.finish().unwrap(), mt.finish().unwrap()]
}

/// A dst sized with `max_encoded_len`, as in Go, grows by `ENCODE_SLACK` on the first encode
/// instead of doubling, and appending many blocks keeps amortized growth.
#[test]
#[cfg_attr(miri, ignore = "1000 encodes of 4 KiB are impractical under miri")]
fn presized_dst_grows_by_slack() {
    let src: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
    let max = max_encoded_len(src.len()).unwrap();
    for level in [Level::Fastest, Level::Smallest, Level::FastestSimd] {
        let mut dst = Vec::with_capacity(max);
        encode(&mut dst, &src, level).unwrap();
        assert!(
            dst.capacity() <= max + ENCODE_SLACK,
            "encode {level:?}: {}",
            dst.capacity()
        );
        let mut dst = Vec::with_capacity(max);
        try_encode(&mut dst, &src, level).unwrap();
        assert!(
            dst.capacity() <= max + ENCODE_SLACK,
            "try_encode {level:?}: {}",
            dst.capacity()
        );
    }
    let mut dst = Vec::new();
    let mut grows = 0;
    for _ in 0..1000 {
        let c = dst.capacity();
        append_encoded(&mut dst, &src, Level::Fastest).unwrap();
        grows += usize::from(dst.capacity() != c);
    }
    assert!(grows < 20, "{grows} reallocations in 1000 appends");
}

/// The emitters write through unchecked stores; debug builds catch a store
/// past `dst`, as they do for the loads.
#[test]
#[cfg(debug_assertions)]
#[cfg_attr(not(panic = "unwind"), ignore = "requires panic = unwind")]
#[should_panic(expected = "i + 4 <= b.len()")]
fn emit_copy_short_dst_panics_in_debug() {
    let mut buf = [0u8; 8];
    emit::emit_copy(&mut buf[..1], 204_800, 4);
}

/// Build a valid block body op by op, returning the body and its output.
///
/// The ops are short and mixed, the shape a real encoder emits only rarely
/// near a block's end: literals of one to four bytes, short matches at
/// offsets past and below 16, fused Copy2 matches, and repeats. A short op
/// spends more source bytes than it writes output bytes, so the decoder's
/// fast loop, which runs while 16 source bytes remain, reaches the last
/// bytes of the output.
fn short_op_block(rng: &mut Xor64) -> (Vec<u8>, Vec<u8>) {
    use emit::{emit_copy, emit_copy_lits2, emit_literal, emit_repeat};
    use format::MIN_COPY2_OFFSET;

    let target = 32 + (rng.next() as usize % 480);
    let mut body = vec![0u8; 16 * target + 64];
    let mut n = 0;
    let mut out: Vec<u8> = Vec::with_capacity(target + 64);
    let mut last_offset = 1;
    let copy = |out: &mut Vec<u8>, offset: usize, length: usize| {
        for _ in 0..length {
            out.push(out[out.len() - offset]);
        }
    };

    let first: Vec<u8> = (0..32 + rng.next() as usize % 48)
        .map(|_| rng.next() as u8)
        .collect();
    n += emit_literal(&mut body[n..], &first);
    out.extend_from_slice(&first);
    while out.len() < target {
        let d = out.len();
        match rng.next() % 6 {
            0 | 1 => {
                // Mostly one to four bytes, sometimes up to 20.
                let most = if rng.next().is_multiple_of(4) { 20 } else { 4 };
                let len = 1 + rng.next() as usize % most;
                let lit: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
                n += emit_literal(&mut body[n..], &lit);
                out.extend_from_slice(&lit);
            }
            2 => {
                let offset = 16 + rng.next() as usize % (d.min(1024) - 15);
                let length = 4 + rng.next() as usize % 13;
                n += emit_copy(&mut body[n..], offset, length);
                copy(&mut out, offset, length);
                last_offset = offset;
            }
            3 => {
                let offset = 1 + rng.next() as usize % 15;
                let length = 4 + rng.next() as usize % 17;
                n += emit_copy(&mut body[n..], offset, length);
                copy(&mut out, offset, length);
                last_offset = offset;
            }
            4 if d + 1 >= MIN_COPY2_OFFSET => {
                let lits: Vec<u8> = (0..1 + rng.next() as usize % 4)
                    .map(|_| rng.next() as u8)
                    .collect();
                let reach = d + lits.len();
                let offset =
                    MIN_COPY2_OFFSET + rng.next() as usize % (reach - MIN_COPY2_OFFSET + 1);
                let length = 4 + rng.next() as usize % 8;
                n += emit_copy_lits2(&mut body[n..], &lits, offset, length);
                out.extend_from_slice(&lits);
                copy(&mut out, offset, length);
                last_offset = offset;
            }
            _ => {
                let length = 1 + rng.next() as usize % 16;
                n += emit_repeat(&mut body[n..], length);
                copy(&mut out, last_offset, length);
            }
        }
    }
    body.truncate(n);
    (body, out)
}

/// The decoder writes nothing past the decoded length. Each body decodes
/// into a buffer of `dlen` bytes followed by a guard of sentinel bytes, and
/// the guard comes back unchanged: on valid blocks of short ops, whose
/// output must also match, and on the same blocks with one byte changed,
/// whose decode may fail anywhere.
#[test]
fn decode_writes_nothing_past_the_decoded_length() {
    const GUARD: usize = 64;
    const SENTINEL: u8 = 0xA5;
    fn decode_guarded(body: &[u8], dlen: usize) -> (Result<(), Error>, Vec<u8>) {
        let mut buf = vec![SENTINEL; dlen + GUARD];
        // SAFETY: `buf` holds `dlen + GUARD` writable bytes, more than the
        // decoder's contract asks for.
        let res = unsafe { decode::minlz_decode(buf.as_mut_ptr(), dlen, body) };
        (res, buf)
    }

    let mut rng = Xor64::new(0x0dd_ba11);
    let blocks = if cfg!(miri) { 64 } else { 20_000 };
    for i in 0..blocks {
        let (body, want) = short_op_block(&mut rng);
        let dlen = want.len();
        let (res, buf) = decode_guarded(&body, dlen);
        res.unwrap_or_else(|e| panic!("block {i}: {e:?}"));
        assert!(buf[..dlen] == want[..], "block {i}: output mismatch");
        assert!(
            buf[dlen..].iter().all(|&b| b == SENTINEL),
            "block {i}: the decoder wrote past dlen = {dlen}: {:?}",
            &buf[dlen..dlen + 16]
        );

        let mut corrupt = body.clone();
        let at = rng.next() as usize % corrupt.len();
        corrupt[at] ^= 1 + (rng.next() as u8 % 255);
        let (_, buf) = decode_guarded(&corrupt, dlen);
        assert!(
            buf[dlen..].iter().all(|&b| b == SENTINEL),
            "block {i}, byte {at} changed: the decoder wrote past dlen = {dlen}"
        );
    }
}

/// TestUltraOffsets: the ultra levels on matches at the offsets where classic copies change, and
/// past the largest.
#[test]
#[cfg_attr(miri, ignore = "the ultra levels on 64 KiB and more")]
fn ultra_offsets() {
    use super::format::MAX_COPY3_OFFSET;
    let mut rng = Xor64::new(1);
    for off in [
        63,
        64,
        1024,
        1025,
        65599,
        65600,
        MAX_COPY3_OFFSET,
        MAX_COPY3_OFFSET + 1,
    ] {
        let mut src: Vec<u8> = (0..off).map(|_| rng.next() as u8).collect();
        for i in off..off + (64 << 10) {
            src.push(src[i - off]);
        }
        for level in [Level::Ultra, Level::UltraSimd] {
            let mut enc = Vec::new();
            encode(&mut enc, &src, level).unwrap();
            let mut dec = Vec::new();
            decode(&mut dec, &enc).unwrap();
            assert!(dec == src, "{level:?} offset {off}: roundtrip mismatch");
            assert!(
                !(level == Level::UltraSimd || off <= MAX_COPY3_OFFSET)
                    || enc.len() <= src.len() - (32 << 10),
                "{level:?} offset {off}: {} bytes, the match was not taken",
                enc.len()
            );
        }
    }
}

/// Inputs of [`classic_output_unchanged`]: text records from a few words, or the same with runs
/// of noise, and long repeats at offsets past 64 KiB.
fn unchanged_input(kind: u8, n: usize) -> Vec<u8> {
    const WORDS: [&str; 12] = [
        "alpha", "beta", "gamma", "delta", "zeta", "theta", "kappa", "omega", "user", "tags",
        "score", "id",
    ];
    let mut x = 0x9e37_79b9_7f4a_7c15_u64 ^ kind as u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut b = Vec::with_capacity(n + 64);
    while b.len() < n {
        let r = next();
        if kind == 1 && r % 7 == 0 {
            b.extend((0..r % 300).map(|_| next() as u8));
        } else if kind == 1 && r % 11 == 0 && b.len() > 100 << 10 {
            let from = b.len() - (70 << 10) - ((r >> 40) % 1000) as usize;
            b.extend_from_within(from..from + 200 + ((r >> 20) % 400) as usize);
        } else {
            let w = |i: u64| WORDS[(i % WORDS.len() as u64) as usize];
            b.extend_from_slice(
                format!(
                    "{{\"id\":{},\"user\":\"{}_{}\",\"tags\":[\"{}\"],\"score\":{}}}\n",
                    r % 1_000_000,
                    w(r >> 20),
                    w(r >> 24),
                    w(r >> 28),
                    r >> 40 & 1023
                )
                .as_bytes(),
            );
        }
    }
    b.truncate(n);
    b
}

/// The classic levels encode without a dictionary as before the encoders took the content of
/// a dictionary: the XXH3 of each block, recorded from the encoders before that change.
#[test]
#[cfg_attr(miri, ignore = "large inputs")]
fn classic_output_unchanged() {
    let sizes = [
        16, 20, 33, 100, 300, 1000, 2048, 2049, 4096, 30000, 65536, 65537, 200_000, 700_000,
    ];
    let mut got = String::new();
    for kind in [0, 1] {
        for n in sizes {
            let src = unchanged_input(kind, n);
            for level in [
                Level::SuperFast,
                Level::Fastest,
                Level::Balanced,
                Level::Smallest,
                Level::Ultra,
            ] {
                if level == Level::Ultra && n > 200_000 {
                    continue;
                }
                let mut enc = Vec::new();
                encode(&mut enc, &src, level).unwrap();
                got += &format!(
                    "{kind} {n} {} {} {:016x}\n",
                    level as i32,
                    enc.len(),
                    crate::xxh3::hash(&enc)
                );
            }
        }
    }
    assert!(
        got == CLASSIC_UNCHANGED,
        "blocks differ from those recorded; now:\n{got}"
    );
}

/// Kind, size, level, block size and XXH3 of the blocks of [`classic_output_unchanged`].
const CLASSIC_UNCHANGED: &str = "\
0 16 -1 18 1238ed65d1a52283
0 16 1 18 1238ed65d1a52283
0 16 2 18 1238ed65d1a52283
0 16 3 18 1238ed65d1a52283
0 16 8 18 1238ed65d1a52283
0 20 -1 22 c334c8c1486c9f5f
0 20 1 22 c334c8c1486c9f5f
0 20 2 22 c334c8c1486c9f5f
0 20 3 22 c334c8c1486c9f5f
0 20 8 22 c334c8c1486c9f5f
0 33 -1 35 e8629b615b96dd1b
0 33 1 35 e8629b615b96dd1b
0 33 2 35 e8629b615b96dd1b
0 33 3 35 e8629b615b96dd1b
0 33 8 35 e8629b615b96dd1b
0 100 -1 102 ab8c0eaba3e3b27e
0 100 1 90 44a72c325eb4f355
0 100 2 83 92ed7c6ab2c766bc
0 100 3 92 8c6deb47da2924ab
0 100 8 85 2e67d9109d7953cb
0 300 -1 212 6dfdb3eac70fbbe0
0 300 1 183 bc5ce63c5678119f
0 300 2 169 b00b51192be27cac
0 300 3 173 d3e3cbb14c312e49
0 300 8 169 e272eb8d7aa0e408
0 1000 -1 489 057dbe023d747528
0 1000 1 431 335bc68ee5be87a0
0 1000 2 400 8c2f14f703b3bb80
0 1000 3 383 18fc66b85ba53261
0 1000 8 379 72d03313bf0f5487
0 2048 -1 861 8d43e2be197db665
0 2048 1 794 dcda2f7ef649186f
0 2048 2 741 9a9e1673965286a0
0 2048 3 684 777d7b2d1c6a339e
0 2048 8 659 c51b232470f816e8
0 2049 -1 860 32d6b1f37499a15c
0 2049 1 787 b7505891f71e9ff1
0 2049 2 742 f9d316f34135c8e5
0 2049 3 685 7bfd5a03e16a8afd
0 2049 8 659 5254948cb9779376
0 4096 -1 1517 18ce513f7f498eff
0 4096 1 1440 875ec95224d0fad7
0 4096 2 1355 ec2278d67725692b
0 4096 3 1209 9dad37fe09528952
0 4096 8 1168 698ce59dd20b0e6d
0 30000 -1 9084 b9b40d8d30871ccc
0 30000 1 9420 39fb06087938bf3a
0 30000 2 8747 29c1d5e31bd8947b
0 30000 3 7542 9f7620b4884c4430
0 30000 8 6904 14fba792ee0fbfa9
0 65536 -1 18796 7ed009a21d4f5d36
0 65536 1 19928 13e003ef1192b88a
0 65536 2 18228 d8679ad9c500128a
0 65536 3 15623 4775eed9df8917e6
0 65536 8 13823 a0654625205750bc
0 65537 -1 18418 b10dd25e446d4348
0 65537 1 18993 c8711480cae3d84f
0 65537 2 16582 135d19c61c5cff8d
0 65537 3 15624 536811f76ed88890
0 65537 8 13823 473cf39cd478dcaa
0 200000 -1 53188 f0d1ed9a2d446c6b
0 200000 1 55231 9066e1c6d5884658
0 200000 2 48471 aaf3d6b1ed4228c6
0 200000 3 45178 3a2609452664305f
0 200000 8 38312 b5450f9b3728c7ab
0 700000 -1 181286 25de37e7587e50ca
0 700000 1 187412 8ba01eaff7245f44
0 700000 2 165246 4d59011d3c33a9a7
0 700000 3 153496 8dd5473f0d2c59de
1 16 -1 18 1474781a9af2243a
1 16 1 18 1474781a9af2243a
1 16 2 18 1474781a9af2243a
1 16 3 18 1474781a9af2243a
1 16 8 18 1474781a9af2243a
1 20 -1 22 40a91ed52b8b335a
1 20 1 22 40a91ed52b8b335a
1 20 2 22 40a91ed52b8b335a
1 20 3 22 40a91ed52b8b335a
1 20 8 22 40a91ed52b8b335a
1 33 -1 35 c3ae0fa71a5dfdc1
1 33 1 35 c3ae0fa71a5dfdc1
1 33 2 35 c3ae0fa71a5dfdc1
1 33 3 35 c3ae0fa71a5dfdc1
1 33 8 35 c3ae0fa71a5dfdc1
1 100 -1 102 75cb7c38ff9131e1
1 100 1 102 75cb7c38ff9131e1
1 100 2 102 75cb7c38ff9131e1
1 100 3 102 75cb7c38ff9131e1
1 100 8 102 75cb7c38ff9131e1
1 300 -1 302 53803dd21d3da3e4
1 300 1 302 53803dd21d3da3e4
1 300 2 276 c90c9832d5a6d40b
1 300 3 276 9d6e20259641dd91
1 300 8 277 03680cc2a9c1f21f
1 1000 -1 681 7e5e846573e1dfef
1 1000 1 600 4db03053c4909094
1 1000 2 535 950b8d362392c881
1 1000 3 518 dcf365a8ef0853c1
1 1000 8 516 3a2a1010976e8c67
1 2048 -1 1333 32a8b4c33ee8ecf9
1 2048 1 1197 1d08080be272cbfe
1 2048 2 1113 b112d627864a53d1
1 2048 3 1057 41a2f2d45bd1d34e
1 2048 8 1045 f8d337ec1b1d1f58
1 2049 -1 1334 529371c3bf6c500e
1 2049 1 1193 2fe60353223ac786
1 2049 2 1114 4ddacf85be3cbc50
1 2049 3 1058 21dd6ab385f85b4a
1 2049 8 1046 3639beba82538881
1 4096 -1 2755 01b9ec4c7780dbce
1 4096 1 2569 6c942e47803c6416
1 4096 2 2434 bf9f246ad85b0628
1 4096 3 2341 74b041eb56cad5d6
1 4096 8 2311 65c576b38b60fe2b
1 30000 -1 17171 e41275ae8f6f7e02
1 30000 1 16602 5efd232c6c40a675
1 30000 2 15860 1b7d64bca4960a54
1 30000 3 15068 5c60ff07408637c4
1 30000 8 14667 5c4d094ae61fd1f5
1 65536 -1 35015 efa1b85ef9b7ea27
1 65536 1 34355 b0977045f8273504
1 65536 2 32688 0ceb5198353eb2fd
1 65536 3 30608 f7aa56159149a063
1 65536 8 29451 ba638481aa45b47c
1 65537 -1 34048 e4e0f304cbe1c4b7
1 65537 1 33510 1c83757ec6459cba
1 65537 2 31413 70944b0225721e20
1 65537 3 30609 b2c290169e6810fd
1 65537 8 29452 9aa63daccb02f8e1
1 200000 -1 89004 1dd065f74adeb53e
1 200000 1 86362 25096682c4be86dd
1 200000 2 80819 2e491929b552ecf8
1 200000 3 78077 77c5b6e7dd747150
1 200000 8 74527 0bd7d6a508e095d9
1 700000 -1 289455 84a18a6ad851e320
1 700000 1 276676 f3f59e683e2014d3
1 700000 2 258113 6c9b5251d94453d2
1 700000 3 248350 0ba19b72031d59ee
";
