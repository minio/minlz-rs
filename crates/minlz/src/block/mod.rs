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

//! The MinLZ block codec.
//!
//! The block format is specified in [`SPEC.md`] §1–§2 and [`SPEC_SIMD.md`], in the repository of
//! the Go implementation. [`decode`](fn@decode) and [`append_decoded`] read classic and SIMD
//! blocks.
//!
//! # SIMD blocks
//!
//! SIMD blocks are a block type added in v1.1 of the format. They store literals and operations
//! in separate Huffman-coded streams, laid out so they can be decoded with SIMD. The `*Simd`
//! [`Level`]s write them.
//!
//! * Each block carries its own Huffman tables, so the SIMD levels pay off for blocks of 64 KiB
//!   and more, such as stream blocks at the default 2 MiB. On small blocks the classic levels
//!   compress faster, and usually decompress faster too.
//! * The delta levels ([`Level::SuperFastSimdDelta`], [`Level::FastestSimdDelta`],
//!   [`Level::BalancedSimdDelta`]) store the first 32 literals of each operation as the difference
//!   to the bytes at the last match offset (`SPEC_SIMD.md` 4.5). That mainly helps binary data,
//!   like tables of numbers, but makes text larger and costs decompression speed.
//!   [`Level::SmallestSimd`] and [`Level::UltraSimd`] decide this themselves.
//! * Decoders for format v1.0 cannot read SIMD blocks. Use the classic levels for data that every
//!   MinLZ decoder must read.
//! * The decoder picks its tier once: AVX-512 on x86-64 CPUs with AVX-512 (F, BW, VL, VBMI,
//!   VBMI2), POPCNT, AVX2 and BMI2; AVX2 on CPUs with AVX2 and BMI2; NEON on 64-bit little-endian
//!   aarch64. Other targets, and Miri, run portable code. The encoders' output does not depend on
//!   the tier.
//!
//! This function writes SIMD blocks only where they pay off:
//!
//! ```
//! use minlz::{Level, decode, encode};
//!
//! fn compress(dst: &mut Vec<u8>, src: &[u8]) -> minlz::Result<()> {
//!     let level = if src.len() >= 64 << 10 { Level::FastestSimd } else { Level::Fastest };
//!     encode(dst, src, level)
//! }
//!
//! let text = b"SIMD blocks decode with AVX-512, AVX2 or NEON. ";
//! let (mut block, mut out) = (Vec::new(), Vec::new());
//! for len in [1 << 10, 256 << 10] {
//!     let src: Vec<u8> = text.iter().cycle().take(len).copied().collect();
//!     compress(&mut block, &src)?;
//!     // `decode` reads both block types.
//!     decode(&mut out, &block)?;
//!     assert_eq!(out, src);
//! }
//! # Ok::<(), minlz::Error>(())
//! ```
//!
//! [`SPEC.md`]: https://github.com/minio/minlz/blob/main/SPEC.md
//! [`SPEC_SIMD.md`]: https://github.com/minio/minlz/blob/main/SPEC_SIMD.md

mod decode;
mod emit;
mod encode_l0;
mod encode_l1;
mod encode_l2;
mod encode_l3;
mod encode_phrase;
mod encode_ultra;
pub(crate) mod format;
mod hash;
mod load_store;
mod match_len;
pub(crate) mod simd;
mod table_pool;

pub(crate) use encode_l3::REHASH_MAX as BEST_REHASH_MAX;
pub(crate) use encode_phrase::phrase_keys;
pub(crate) use encode_ultra::{Snap as UltraSnap, hash_bits as ultra_hash_bits};
pub use format::{MAX_BLOCK_SIZE, max_encoded_len};

use crate::Error;
use crate::dict::{Dict, DictBlock, MINLZ_DICT_BLOCK_TYPE, MINLZ_PHRASE_BLOCK_TYPE};

/// Spare bytes the classic encoders get past [`max_encoded_len`]. Like Go's `encodeBlockBest`,
/// L3 checks its size limit before it writes a literal header and a copy, so its last emission
/// can end up to 9 bytes past that length; such a block is discarded as incompressible.
pub(crate) const ENCODE_SLACK: usize = 16;

/// Compression level for [`encode`].
///
/// The discriminants are the Go API's int levels (`LevelFastest = 1`, …), so `level as i32`
/// and [`i32::from`] give Go's level, and [`Level::try_from`] converts back.
///
/// The SIMD levels write SIMD blocks, which need a decoder for MinLZ format specification v1.1
/// or later; streams store them as SIMD chunks (`SPEC.md` 4.5B). SIMD blocks typically compress
/// better than classic ones, and decompress faster on platforms with SIMD when blocks are 64 KiB
/// or more. See [SIMD blocks](crate::block#simd-blocks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[non_exhaustive]
pub enum Level {
    /// The fastest compression level. It takes significant shortcuts and usually compresses
    /// much worse; use it only if [`Level::Fastest`] is confirmed to be too slow.
    /// Maps to Go's `LevelSuperFast` (-1) / `encodeFastBlockGo`.
    SuperFast = -1,
    /// Single-pass with a 15-bit (or 13-bit for ≤64 KiB inputs) hash table.
    /// Maps to Go's `LevelFastest` / `encodeBlockGo`.
    Fastest = 1,
    /// Two-table encoder.  Maps to Go's `LevelBalanced` / `encodeBlockBetterGo`.
    Balanced = 2,
    /// Multi-candidate, size-scored encoder.  Maps to Go's
    /// `LevelSmallest` / `encodeBlockBest`.
    Smallest = 3,
    /// The fastest SIMD compression level.
    /// It takes shortcuts that cost compression; use it only if [`Level::FastestSimd`] is
    /// confirmed to be too slow.
    /// Go's `LevelSuperFastSIMD` (4).
    SuperFastSimd = 4,
    /// Fast SIMD compression with a good ratio, the SIMD counterpart of [`Level::Fastest`].
    /// Go's `LevelFastestSIMD` (5).
    FastestSimd = 5,
    /// A balance between compression and speed, the SIMD counterpart of [`Level::Balanced`].
    /// This is targeted to be approximately half the speed of [`Level::FastestSimd`].
    /// Go's `LevelBalancedSIMD` (6).
    BalancedSimd = 6,
    /// Will attempt the best possible compression, the SIMD counterpart of [`Level::Smallest`].
    /// There is no speed target for this level. It always tries both plain and delta literals.
    /// Go's `LevelSmallestSIMD` (7).
    SmallestSimd = 7,
    /// Searches much harder for matches than [`Level::Smallest`], and picks the combination of
    /// matches and literals that codes smallest. Output is on average 1-11% smaller than
    /// [`Level::Smallest`], more with larger blocks. Compressing blocks of 2 MiB and more is about
    /// 20 times slower, and up to 75 times on very compressible data, such as logs. Compressing a
    /// block of 8 MiB takes about 90 MB of memory. Only after blocks of up to 1 MiB does the
    /// thread keep the parser for its next block: up to 12 MiB of tables, and the sequences.
    /// Go's `LevelUltra` (8).
    Ultra = 8,
    /// [`Level::Ultra`] for SIMD blocks. Output is on average 4-13% smaller than
    /// [`Level::SmallestSimd`], and practically never larger. Compressing a block of 8 MiB takes
    /// about 150 MB of memory. The thread keeps the parser as [`Level::Ultra`] does.
    /// Go's `LevelUltraSIMD` (9).
    UltraSimd = 9,
    /// [`Level::SuperFastSimd`] with delta literals, which are mainly useful for binary encoded
    /// data and have a small decode penalty. Go's `LevelSuperFastSIMD | LevelSIMDDelta` (260).
    SuperFastSimdDelta = 4 | 256,
    /// [`Level::FastestSimd`] with delta literals. Go's `LevelFastestSIMD | LevelSIMDDelta` (261).
    FastestSimdDelta = 5 | 256,
    /// [`Level::BalancedSimd`] with delta literals. Go's `LevelBalancedSIMD | LevelSIMDDelta` (262).
    BalancedSimdDelta = 6 | 256,
}

impl Level {
    /// Reports whether the level writes SIMD blocks, which need a decoder for MinLZ format
    /// specification v1.1 or later.
    pub const fn is_simd(self) -> bool {
        match self {
            Level::SuperFast
            | Level::Fastest
            | Level::Balanced
            | Level::Smallest
            | Level::Ultra => false,
            Level::SuperFastSimd
            | Level::FastestSimd
            | Level::BalancedSimd
            | Level::SmallestSimd
            | Level::UltraSimd
            | Level::SuperFastSimdDelta
            | Level::FastestSimdDelta
            | Level::BalancedSimdDelta => true,
        }
    }
}

impl TryFrom<i32> for Level {
    type Error = Error;

    /// Convert from Go's int levels (`-1`, `1`-`9`, `260`-`262`); any other value
    /// is [`Error::InvalidLevel`].
    fn try_from(v: i32) -> Result<Self, Error> {
        match v {
            -1 => Ok(Level::SuperFast),
            1 => Ok(Level::Fastest),
            2 => Ok(Level::Balanced),
            3 => Ok(Level::Smallest),
            4 => Ok(Level::SuperFastSimd),
            5 => Ok(Level::FastestSimd),
            6 => Ok(Level::BalancedSimd),
            7 => Ok(Level::SmallestSimd),
            8 => Ok(Level::Ultra),
            9 => Ok(Level::UltraSimd),
            260 => Ok(Level::SuperFastSimdDelta),
            261 => Ok(Level::FastestSimdDelta),
            262 => Ok(Level::BalancedSimdDelta),
            _ => Err(Error::InvalidLevel),
        }
    }
}

impl From<Level> for i32 {
    fn from(l: Level) -> i32 {
        l as i32
    }
}

/// Options of how SIMD blocks are encoded, beyond their [`Level`], which trade a larger output for
/// faster decompression. Equivalent to Go's `EncodeOption`s.
///
/// The options are hints: levels they don't apply to ignore them, and the classic levels ignore
/// all. The output stays a regular SIMD block that every decoder of the format reads.
/// [`encode_opt`] takes them for a block, [`Dict::encode`] for a block with a dictionary, and
/// [`WriterBuilder::encode_options`](crate::stream::WriterBuilder::encode_options) for a stream.
///
/// [`EncodeOptions::new`], the default, is the encoding without options. A step above the range
/// of its option fails the encode that takes it with [`Error::InvalidInput`].
///
/// How much each option gains depends on the data and the CPU, and options don't add up: two
/// together can gain less than each alone. The README of the Go implementation has measurements
/// (`Tuning Decompression Speed`).
///
/// ```
/// use minlz::{EncodeOptions, Level, decode, encode_opt};
///
/// let src = b"Options trade size for decode speed. ".repeat(4000);
/// let opts = EncodeOptions::new().shape_tables(true).split_long(1);
/// let (mut block, mut out) = (Vec::new(), Vec::new());
/// encode_opt(&mut block, &src, Level::BalancedSimd, &opts)?;
/// decode(&mut out, &block)?;
/// assert_eq!(out, src);
/// # Ok::<(), minlz::Error>(())
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct EncodeOptions {
    no_overlap: u8,
    split_long: u8,
    max_len: u8,
    entropy: u8,
    op_cost: u8,
    back_ref: u8,
    min_match: u8,
    near_align: bool,
    shape: bool,
    no_delta: bool,
    big_chunks: bool,
    small_chunks: bool,
    lit_only: bool,
}

impl EncodeOptions {
    /// The encoding without options.
    pub const fn new() -> Self {
        EncodeOptions {
            no_overlap: 0,
            split_long: 0,
            max_len: 0,
            entropy: 0,
            op_cost: 0,
            back_ref: 0,
            min_match: 0,
            near_align: false,
            shape: false,
            no_delta: false,
            big_chunks: false,
            small_chunks: false,
            lit_only: false,
        }
    }

    /// Splits the matches that overlap their own output at offsets below 16 (step 1), 32 (2) or
    /// 64 (3) into operations that don't, so decoders that copy 16, 32 or 64 bytes at a time, as
    /// NEON, AVX2 and AVX-512 do, copy each whole. That decodes faster on some platforms, for
    /// larger blocks of short repeats. With 0, [`Level::SuperFastSimd`] splits them below 32
    /// where that costs few operations, except with delta literals. Go's `EncoderNoOverlap`.
    pub const fn no_overlap(self, step: u8) -> Self {
        Self {
            no_overlap: step,
            ..self
        }
    }

    /// Codes literal runs and matches of 33 bytes or more as operations of 32 bytes, which
    /// decoders that leave their main loop for longer ones run faster, for a larger size: step 1
    /// those of 33 to 63 bytes, 2 every length over 32. See [`max_length`](Self::max_length) for
    /// longer ones. Go's `EncoderSplitLong`.
    pub const fn split_long(self, step: u8) -> Self {
        Self {
            split_long: step,
            ..self
        }
    }

    /// Limits the literal runs and matches of an operation, which can be 288 bytes, to 128 (step
    /// 1), 96 (2) or 64 bytes (3), in parts of that length. Decoders copy the bytes over 32 or 64
    /// of an operation in a loop, which then takes one or a few passes. Blocks get larger. With
    /// [`split_long(1)`](Self::split_long), operations are then of up to 32 bytes or of this
    /// length. Go's `EncoderMaxLength`.
    pub const fn max_length(self, step: u8) -> Self {
        Self {
            max_len: step,
            ..self
        }
    }

    /// Leaves data uncompressed where compression saves few bytes, or few bits per byte, and
    /// keeps Huffman tables unless new ones save more. Both decode faster, for a larger size.
    /// Steps 0 (as the level does) to 6 (no compression beyond matches); step 1 only leaves data
    /// that compresses by less than 1/16 uncompressed. Go's `EncoderEntropyLimit`.
    pub const fn entropy_limit(self, step: u8) -> Self {
        Self {
            entropy: step,
            ..self
        }
    }

    /// Makes [`Level::SmallestSimd`] and [`Level::UltraSimd`] take fewer, longer matches, which
    /// decode faster, for a larger size. Steps 0 (as the level does) to 4 (the fewest). Go's
    /// `EncoderOpCost`.
    pub const fn op_cost(self, step: u8) -> Self {
        Self {
            op_cost: step,
            ..self
        }
    }

    /// Limits how far back matches copy from, so they read memory closer to what they write:
    /// 1 MiB (step 1), 256 KiB (2) or 64 KiB (3). Blocks get larger. Go's `EncoderLimitBackRef`.
    pub const fn limit_back_ref(self, step: u8) -> Self {
        Self {
            back_ref: step,
            ..self
        }
    }

    /// Leaves shorter matches as literals, so blocks take fewer, longer matches, which decode
    /// faster, for a larger size: matches of 5 bytes, and 6 from 1 KiB back (step 1), or of 6
    /// (2), 8 (3), 10 (4) or 12 bytes (5). From step 2, matches at the repeat offset may be 2 bytes
    /// shorter, as they code no offset. [`Level::SuperFastSimd`] and [`Level::FastestSimd`]
    /// ignore step 1, as they take few matches that short. Go's `EncoderMinMatch`.
    pub const fn min_match(self, step: u8) -> Self {
        Self {
            min_match: step,
            ..self
        }
    }

    /// Sets whether [`Level::BalancedSimd`], [`Level::SmallestSimd`] and [`Level::UltraSimd`]
    /// copy some short matches from farther back, where the decoder doesn't wait for the bytes it
    /// has just written. That decodes faster on some platforms, such as Neoverse V2 and V3 and
    /// Zen 3, for a slightly larger size. Balanced then encodes slower. Off by default. Go's
    /// `EncoderNearAlign`.
    pub const fn near_align(self, on: bool) -> Self {
        Self {
            near_align: on,
            ..self
        }
    }

    /// Sets whether SIMD blocks shape their Huffman tables to decode faster, for slightly larger
    /// blocks and slower encoding. Off by default. Go's `EncoderShapeTables`.
    pub const fn shape_tables(self, on: bool) -> Self {
        Self { shape: on, ..self }
    }

    /// Sets whether [`Level::SmallestSimd`] and [`Level::UltraSimd`] may store the literals of a
    /// chunk as deltas where that makes it smaller, as they do by default. Delta literals decode
    /// slower. The `*SimdDelta` levels ask for them at the other levels. Go's `EncoderDelta`.
    pub const fn delta(self, on: bool) -> Self {
        Self {
            no_delta: !on,
            ..self
        }
    }

    /// Sets whether SIMD blocks have chunks of up to 65535 operations instead of 32768. Fewer
    /// chunks decode faster where a decoder's cache holds the larger streams of a chunk. Off by
    /// default. Of `big_chunks(true)` and [`small_chunks(true)`](Self::small_chunks), the last
    /// one applies. Go's `EncoderBigChunks`.
    pub const fn big_chunks(self, on: bool) -> Self {
        Self {
            big_chunks: on,
            small_chunks: self.small_chunks && !on,
            ..self
        }
    }

    /// Sets whether SIMD blocks have chunks of up to 16384 operations instead of 32768. Smaller
    /// chunks can decode faster where a decoder's cache holds only their smaller streams. Off by
    /// default. Of [`big_chunks(true)`](Self::big_chunks) and `small_chunks(true)`, the last one
    /// applies. Go's `EncoderSmallChunks`.
    pub const fn small_chunks(self, on: bool) -> Self {
        Self {
            small_chunks: on,
            big_chunks: self.big_chunks && !on,
            ..self
        }
    }

    /// Sets whether SIMD blocks code every byte as a literal, with no matches: only Huffman codes
    /// compress them. Compressing is then very fast and decompressing needs no matches, for a
    /// larger size on most data. The options for matches have no effect with it. Off by default.
    /// Go's `EncoderLiteralsOnly`.
    pub const fn literals_only(self, on: bool) -> Self {
        Self {
            lit_only: on,
            ..self
        }
    }

    /// Checks that the steps are in range, and returns why one isn't.
    pub(crate) fn check(&self) -> Result<(), &'static str> {
        use simd::opts::{
            BACK_REFS, ENTROPY_LIMIT, MAX_OPS, MIN_MATCH, OP_COSTS, SPLIT, SPLIT_BELOW,
        };
        let steps = [
            (
                self.no_overlap,
                SPLIT_BELOW.len(),
                "no_overlap step above 3",
            ),
            (self.split_long, SPLIT.len(), "split_long step above 2"),
            (self.max_len, MAX_OPS.len(), "max_length step above 3"),
            (
                self.entropy,
                ENTROPY_LIMIT.len(),
                "entropy_limit step above 6",
            ),
            (self.op_cost, OP_COSTS.len(), "op_cost step above 4"),
            (
                self.back_ref,
                BACK_REFS.len(),
                "limit_back_ref step above 3",
            ),
            (self.min_match, MIN_MATCH.len(), "min_match step above 5"),
        ];
        match steps.iter().find(|s| s.0 as usize >= s.1) {
            Some(s) => Err(s.2),
            None => Ok(()),
        }
    }
}

/// Encode `src` as a MinLZ block, *replacing* the contents of `dst`.
///
/// Equivalent to Go's `Encode(dst, src, level)`.  `dst` is cleared and then
/// filled with the encoded block.
pub fn encode(dst: &mut Vec<u8>, src: &[u8], level: Level) -> Result<(), Error> {
    dst.clear();
    append_encoded(dst, src, level)
}

/// Encode `src` as a MinLZ block, *appending* to `dst`.
///
/// Equivalent to Go's `AppendEncoded(dst, src, level)`.
pub fn append_encoded(dst: &mut Vec<u8>, src: &[u8], level: Level) -> Result<(), Error> {
    append_encoded_opt(dst, src, level, &EncodeOptions::new())
}

/// [`encode`] with the options `opts`, *replacing* the contents of `dst`.
///
/// Equivalent to Go's `EncodeOpt(dst, src, level, opts...)`.
///
/// # Errors
/// [`Error::InvalidInput`] if a step of `opts` is out of range, also at the levels the options
/// don't apply to, and [`Error::TooLarge`] as [`encode`] gives it.
pub fn encode_opt(
    dst: &mut Vec<u8>,
    src: &[u8],
    level: Level,
    opts: &EncodeOptions,
) -> Result<(), Error> {
    dst.clear();
    append_encoded_opt(dst, src, level, opts)
}

/// [`append_encoded`] with the options `opts`.
///
/// # Errors
/// As [`encode_opt`].
pub fn append_encoded_opt(
    dst: &mut Vec<u8>,
    src: &[u8],
    level: Level,
    opts: &EncodeOptions,
) -> Result<(), Error> {
    opts.check().map_err(Error::InvalidInput)?;
    let max = max_encoded_len(src.len()).ok_or(Error::TooLarge)?;
    reserve_room(dst, max);
    let start = dst.len();
    // Worst case: a single literal block (header + raw bytes).
    if src.len() < format::MIN_NON_LITERAL_BLOCK_SIZE {
        encode_uncompressed(dst, src);
        return Ok(());
    }

    // Layout: [tag=0][varint(len)][compressed body], or [tag=0][SIMD block].
    dst.push(0);
    // Reserve worst-case body length so the encoder can write via index.
    dst.resize(start + max + ENCODE_SLACK, 0);

    let n = encode_body(&mut dst[start + 1..], src, level, opts);
    if n > 0 {
        dst.truncate(start + 1 + n);
        Ok(())
    } else {
        // Not compressible: fall back to an uncompressed block.
        dst.truncate(start);
        encode_uncompressed(dst, src);
        Ok(())
    }
}

/// Reserves the encoders' room after `dst`. An empty `dst`, such as one made with Go's idiom
/// `with_capacity(max_encoded_len(n))`, grows by the slack instead of doubling; appends keep
/// amortized growth.
pub(crate) fn reserve_room(dst: &mut Vec<u8>, max: usize) {
    if dst.is_empty() {
        dst.reserve_exact(max + ENCODE_SLACK);
    } else {
        dst.reserve(max + ENCODE_SLACK);
    }
}

/// Try to encode `src` at the given [`Level`]; on success, append the block to
/// `dst` and return `true`. Returns `false` (leaving `dst` unchanged) if the
/// input is too small or does not compress to fewer bytes than the input — the
/// give-up path, parity with Go `TryEncode` returning `nil`.
///
/// # Example
///
/// Store a value compressed only when that saves space, so values that do not compress are
/// read without decoding. The first byte says which form follows.
///
/// ```
/// use minlz::{Level, decode, try_encode};
///
/// fn pack(value: &[u8]) -> minlz::Result<Vec<u8>> {
///     let mut stored = vec![1];
///     if !try_encode(&mut stored, value, Level::Fastest)? {
///         stored[0] = 0;
///         stored.extend_from_slice(value);
///     }
///     Ok(stored)
/// }
///
/// fn unpack(stored: &[u8]) -> minlz::Result<Vec<u8>> {
///     let mut value = Vec::new();
///     match stored.split_first() {
///         Some((1, block)) => decode(&mut value, block)?,
///         Some((0, raw)) => value.extend_from_slice(raw),
///         _ => return Err(minlz::Error::Corrupt("unknown form")),
///     }
///     Ok(value)
/// }
///
/// # fn random_bytes(n: usize) -> Vec<u8> {
/// #     let mut x = 0x9e37_79b9_7f4a_7c15_u64;
/// #     (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 32) as u8 }).collect()
/// # }
/// let text = b"to be, or not to be, that is the question. ".repeat(20);
/// let noise = random_bytes(1000);
/// assert_eq!(pack(&text)?[0], 1);
/// assert_eq!(pack(&noise)?[0], 0);
/// for value in [&text[..], &noise] {
///     assert_eq!(unpack(&pack(value)?)?, value);
/// }
/// # Ok::<(), minlz::Error>(())
/// ```
pub fn try_encode(dst: &mut Vec<u8>, src: &[u8], level: Level) -> Result<bool, Error> {
    let max = max_encoded_len(src.len()).ok_or(Error::TooLarge)?;
    if src.len() < format::MIN_NON_LITERAL_BLOCK_SIZE {
        return Ok(false);
    }
    reserve_room(dst, max);
    let start = dst.len();
    dst.push(0);
    dst.resize(start + max + ENCODE_SLACK, 0);

    let n = encode_body(&mut dst[start + 1..], src, level, &EncodeOptions::new());
    // Go's TryEncode also rejects "compressed >= src.len()" (see encode.go).
    if n > 0 && 1 + n < src.len() {
        dst.truncate(start + 1 + n);
        Ok(true)
    } else {
        dst.truncate(start);
        Ok(false)
    }
}

/// Decode a MinLZ block into `dst`.
///
/// On success `dst` holds the decoded bytes; on error it is empty.
/// Equivalent to Go's `Decode(dst, src)` (without the Snappy/S2 fallback).
///
/// As Go's `Decode` reuses `dst`, a SIMD block decodes over the bytes `dst` holds and zero-fills
/// only the rest of its output first, so clearing a reused `Vec` costs a zero-fill.
pub fn decode(dst: &mut Vec<u8>, src: &[u8]) -> Result<(), Error> {
    decode_at(dst, 0, src)
}

/// Append the decoded form of `src` to `dst`. On error `dst` is unchanged.
///
/// Equivalent to Go's `AppendDecoded(dst, src)`. A SIMD block zero-fills the spare capacity it
/// decodes into.
pub fn append_decoded(dst: &mut Vec<u8>, src: &[u8]) -> Result<(), Error> {
    decode_at(dst, dst.len(), src)
}

/// Decodes `src` into `dst` from `start`, keeping `dst[..start]`, all `dst` keeps on error.
pub(crate) fn decode_at(dst: &mut Vec<u8>, start: usize, src: &[u8]) -> Result<(), Error> {
    let (body, dlen) = match parse_header(src).inspect_err(|_| dst.truncate(start))? {
        Header::Simd { block, size } => return simd::decode_at(dst, start, size, block),
        Header::Dict { .. } => {
            dst.truncate(start);
            return Err(Error::DictMissing);
        }
        Header::Literal(lits) => {
            dst.truncate(start);
            dst.extend_from_slice(lits);
            return Ok(());
        }
        Header::Classic { body, dlen } => (body, dlen),
    };
    dst.truncate(start);
    dst.reserve(dlen);
    // SAFETY: we just reserved enough room; `dst.as_mut_ptr().add(start)`
    // points to at least `dlen` writable bytes.  The decoder writes `dlen`
    // valid bytes on success.
    unsafe {
        let dst_ptr = dst.as_mut_ptr().add(start);
        decode::minlz_decode(dst_ptr, dlen, body)?;
        dst.set_len(start + dlen);
    }
    Ok(())
}

/// Decodes `src`, a block that uses no dictionary, to `buf[start..]`, and returns its decoded
/// size. Unlike [`decode_at`], it keeps the bytes `buf` holds past the output, so SIMD blocks
/// zero-fill only where `buf` grows past its largest output. On error, `buf` keeps its length,
/// but for a SIMD block, which may have grown it.
///
/// # Panics
/// If `buf` is shorter than `start`.
pub(crate) fn decode_into(buf: &mut Vec<u8>, start: usize, src: &[u8]) -> Result<usize, Error> {
    assert!(buf.len() >= start);
    let (body, dlen) = match parse_header(src)? {
        Header::Dict { .. } => return Err(Error::DictMissing),
        Header::Simd { block, size } => {
            if buf.len() < start + size {
                buf.resize(start + size, 0);
            }
            simd::decode_simd(&mut buf[start..start + size], block)?;
            return Ok(size);
        }
        Header::Literal(lits) => {
            let n = lits.len().min(buf.len() - start);
            buf[start..start + n].copy_from_slice(&lits[..n]);
            buf.extend_from_slice(&lits[n..]);
            return Ok(lits.len());
        }
        Header::Classic { body, dlen } => (body, dlen),
    };
    let end = start + dlen;
    buf.reserve(end.saturating_sub(buf.len()));
    // SAFETY: `buf` has room for `end` bytes, and the decoder fills `buf[start..end]` on
    // success, so `buf[..end]` is initialised then.
    unsafe {
        decode::minlz_decode(buf.as_mut_ptr().add(start), dlen, body)?;
        if buf.len() < end {
            buf.set_len(end);
        }
    }
    Ok(dlen)
}

/// Decodes `blk`, a MinLZ block of type 3 or 5 of `dict`, into `dst` from `start`, keeping
/// `dst[..start]`, all `dst` keeps on error.
///
/// The content stays in `dict` (the relocating layout): `dst` gets the output alone, and copies
/// from before the block read the content in `dict`.
pub(crate) fn decode_dict_at(
    dst: &mut Vec<u8>,
    start: usize,
    dict: &Dict,
    blk: &DictBlock<'_>,
) -> Result<(), Error> {
    dst.truncate(start);
    let book = minlz_dict_book(dict, blk)?;
    dst.reserve(blk.size);
    // SAFETY: `blk.size` bytes are writable at `start`, and the decoder fills them on success.
    // The content is padded, and the book is the dictionary's, whose directory leaves PAD bytes
    // after each offset; neither is in `dst`. The dictionary's repeat offset is at least 1.
    unsafe {
        let dst_ptr = dst.as_mut_ptr().add(start);
        let cont = dict.content().padded();
        decode::minlz_decode_reloc(dst_ptr, blk.size, blk.body, dict.repeat(), cont, book)?;
        dst.set_len(start + blk.size);
    }
    Ok(())
}

/// [`decode_dict_at`] to `dst`, which has the decoded size.
///
/// # Panics
/// If `dst` doesn't have the decoded size.
pub(crate) fn decode_dict_to(
    dst: &mut [u8],
    dict: &Dict,
    blk: &DictBlock<'_>,
) -> Result<(), Error> {
    assert_eq!(dst.len(), blk.size);
    let book = minlz_dict_book(dict, blk)?;
    // SAFETY: `dst` has `blk.size` writable bytes, and as it is borrowed mutably, the content
    // and the book of `dict` don't overlap it. The content is padded, and the book is the
    // dictionary's, whose directory leaves PAD bytes after each offset. The dictionary's repeat
    // offset is at least 1.
    unsafe {
        let cont = dict.content().padded();
        decode::minlz_decode_reloc(
            dst.as_mut_ptr(),
            blk.size,
            blk.body,
            dict.repeat(),
            cont,
            book,
        )
    }
}

/// Decodes `blk`, a MinLZ block of type 3 or 5 of `dict`, to `buf[start..start + blk.size]`,
/// after the content of `dict`, `buf[start - cl..start]` (the contiguous layout of `SPEC_DICT.md`
/// Appendix B), which it doesn't check against `dict` and never writes. Copies don't reach
/// before the content. It keeps the bytes `buf` holds past the output, and on error its length.
///
/// # Panics
/// If `buf` is shorter than `start`, or the content doesn't fit before `start`.
pub(crate) fn decode_dict_into(
    buf: &mut Vec<u8>,
    start: usize,
    dict: &Dict,
    blk: &DictBlock<'_>,
) -> Result<(), Error> {
    let cl = dict.content_size();
    assert!(
        start >= cl && buf.len() >= start,
        "buf holds no content of {cl} bytes before {start}"
    );
    let book = minlz_dict_book(dict, blk)?;
    let end = start + blk.size;
    buf.reserve(end.saturating_sub(buf.len()));
    // SAFETY: the content's `cl` bytes before `start` are initialised and `buf` has room for
    // `end` bytes, which the decoder fills from `start` on success, so `buf[..end]` is
    // initialised then. The book is the dictionary's, whose directory leaves PAD bytes after
    // each offset, outside `buf`. The dictionary's repeat offset is at least 1.
    unsafe {
        let base = buf.as_mut_ptr().add(start - cl);
        decode::minlz_decode_after(base, cl, cl + blk.size, blk.body, dict.repeat(), book)?;
        if buf.len() < end {
            buf.set_len(end);
        }
    }
    Ok(())
}

/// Returns the phrase book that `blk`, a MinLZ block of `dict`, reads: none for type 3, that of
/// `dict` for type 5. Checks the rule of `SPEC_DICT.md` 2.2 that the decoder doesn't: a block
/// is not larger than its decoded size.
fn minlz_dict_book<'a>(
    dict: &'a Dict,
    blk: &DictBlock<'_>,
) -> Result<Option<decode::Book<'a>>, Error> {
    if blk.body.len() > blk.size {
        return Err(Error::Corrupt("compressed larger than decoded size"));
    }
    match blk.typ {
        MINLZ_DICT_BLOCK_TYPE => Ok(None),
        MINLZ_PHRASE_BLOCK_TYPE => match dict.phrases() {
            Some(p) => Ok(Some(decode::Book {
                buf: p.book(),
                dir: p.dir(),
            })),
            None => Err(Error::Corrupt(
                "block uses a phrase book the dictionary lacks",
            )),
        },
        _ => Err(Error::Unsupported),
    }
}

/// Returns the uncompressed length of a MinLZ block, also of one that uses a dictionary, which only
/// [`Dict::decode`](crate::Dict::decode) decodes.
///
/// Equivalent to Go's `DecodedLen(src)`, which gives the length of such a block with
/// `ErrDictMissing`.
pub fn decoded_len(src: &[u8]) -> Result<usize, Error> {
    Ok(parse_header(src)?.decoded_len())
}

/// Returns `Some(uncompressed_size)` if `src` looks like a MinLZ block (leading
/// 0 byte), or `None` if it does not (e.g. a Snappy/S2 stream, which is out of
/// scope). `Err` only on a malformed MinLZ header. A block that uses a dictionary is a MinLZ
/// block with its size, which only [`Dict::decode`](crate::Dict::decode) decodes.
///
/// Replaces a bare `(bool, usize)`: the size is meaningful exactly when the
/// answer is "yes", which `Option` expresses directly. Full validation still
/// happens inside [`decode`].
pub fn is_minlz(src: &[u8]) -> Result<Option<usize>, Error> {
    if src.is_empty() {
        return Err(Error::Corrupt("empty input"));
    }
    if src[0] != 0 {
        // Snappy/S2 fallback is out of scope.
        return Ok(None);
    }
    Ok(Some(parse_header(src)?.decoded_len()))
}

/// A parsed block header.
enum Header<'a> {
    /// An uncompressed block: its bytes.
    Literal(&'a [u8]),
    /// A classic block: its body and decoded length.
    Classic { body: &'a [u8], dlen: usize },
    /// A SIMD block from its flags byte, and its decoded size.
    Simd { block: &'a [u8], size: usize },
    /// A block of type 2-5, which uses a dictionary: its decoded size, without the content.
    Dict { size: usize },
}

impl Header<'_> {
    fn decoded_len(&self) -> usize {
        match *self {
            Header::Literal(lits) => lits.len(),
            Header::Classic { dlen, .. } => dlen,
            Header::Simd { size, .. } | Header::Dict { size } => size,
        }
    }
}

fn parse_header(src: &[u8]) -> Result<Header<'_>, Error> {
    if src.is_empty() {
        return Err(Error::Corrupt("empty input"));
    }
    if src.len() == 1 {
        // Single byte: must be 0 (0-byte block).
        if src[0] == 0 {
            return Ok(Header::Literal(&[]));
        }
        return Err(Error::Corrupt("invalid single-byte block"));
    }
    if src[0] != 0 {
        // Snappy/S2 fallback path — refused here.
        return Err(Error::Corrupt("snappy/s2 stream not supported"));
    }
    let after_magic = &src[1..];
    let (v, n) =
        format::get_uvarint(after_magic).ok_or(Error::Corrupt("bad decoded-length varint"))?;
    if v >= 1 << 24 {
        if (2..=5).contains(&(v >> 24)) {
            return match (v & ((1 << 24) - 1)) as usize {
                0 => Err(Error::Corrupt("bad size of a dictionary block")),
                size if size > MAX_BLOCK_SIZE => Err(Error::TooLarge),
                size => Ok(Header::Dict { size }),
            };
        }
        let (size, block) = simd::simd_header(after_magic)?;
        return Ok(Header::Simd { block, size });
    }
    if v > MAX_BLOCK_SIZE as u64 {
        return Err(Error::TooLarge);
    }
    let dlen = v as usize;
    let body = &after_magic[n..];
    // Order matches Go's isMinLZ: body-empty before the v==0 short-circuit.
    if body.is_empty() {
        return Err(Error::Corrupt("empty block body"));
    }
    if dlen == 0 {
        return Ok(Header::Literal(body));
    }
    if dlen < body.len() {
        // A compressed block may not be larger than the decompressed block.
        return Err(Error::Corrupt("compressed larger than decoded size"));
    }
    Ok(Header::Classic { body, dlen })
}

pub(crate) fn encode_uncompressed(dst: &mut Vec<u8>, src: &[u8]) {
    if src.is_empty() {
        dst.push(0);
        return;
    }
    dst.push(0);
    dst.push(0);
    dst.extend_from_slice(src);
}

// ----- Stream-codec helpers ----------------------------------------------
//
// The standalone block format produced by [`encode`] / [`append_encoded`]
// has a leading `0` marker byte that distinguishes it from a Snappy or S2
// block.  When a MinLZ block is embedded in a stream chunk (types 0x02 or
// 0x03), the chunk type itself identifies it, so the leading marker is
// omitted.  The three helpers below speak that "chunk body" form.

/// Encode `src` as a MinLZ stream-chunk body to `dst[start..]` and return its
/// size: `varint(dlen) + body`, no leading `0` marker, for a 0x02 chunk, or a
/// SIMD block, whose header holds its type, for a 0x10 chunk at the SIMD
/// levels.  Returns 0 if compression isn't worthwhile (caller should emit a
/// 0x01 chunk).
///
/// `dst` grows to [`max_encoded_len`] + [`ENCODE_SLACK`] bytes past `start`
/// and keeps its length: the bytes after the body are left from earlier
/// blocks.  The encoders only write their output, so a stream reuses `dst`
/// for every block without zeroing it again (Go's `Writer.encodeBlock` on its
/// `obuf`). SIMD blocks take the options `opts`, which must be in range.
pub(crate) fn encode_chunk_body(
    dst: &mut Vec<u8>,
    start: usize,
    src: &[u8],
    level: Level,
    opts: &EncodeOptions,
) -> Result<usize, Error> {
    let max = max_encoded_len(src.len()).ok_or(Error::TooLarge)?;
    let end = start + max + ENCODE_SLACK;
    if dst.len() < end {
        dst.resize(end, 0);
    }
    let n = encode_body(&mut dst[start..end], src, level, opts);
    Ok(if n < src.len() { n } else { 0 })
}

/// The chunk that a stream stores a block in, by the block's type: MinLZ blocks (types 0, 3 and
/// 5) in chunk 0x02, SIMD blocks (types 1, 2 and 4) in chunk 0x10 (`SPEC_DICT.md` 3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChunkBlock {
    MinLz,
    Simd,
}

/// Encodes a block with the dictionary `dict` as a stream-chunk body to `dst[start..]`, as
/// [`encode_chunk_body`] does without one, and returns its size and the chunk it goes in. The size
/// is 0 if the block doesn't compress; the stream then stores it in a 0x01 chunk.
///
/// `src` is the content of `dict` followed by the block, `src[dict.content_size()..]`: stream
/// writers keep the content in front of each input buffer, so encoders can resume after it where
/// the block is. The content and the block fit [`MAX_BLOCK_SIZE`].
///
/// The encoders that fill this in keep to:
/// - The body is the block without its indicator byte: for [`ChunkBlock::MinLz`] the header
///   varint (the decoded size of the block or'ed with its type << 24) and the body of a block of
///   type 0, 3 or 5; for [`ChunkBlock::Simd`] a SIMD block of type 1, 2 or 4.
/// - SIMD blocks only at the SIMD levels, whose streams have the SIMD flag.
/// - The size is less than that of the block, else 0.
/// - `dst` grows to what the encoder needs past `start` and keeps its length: streams reuse it
///   without zeroing it again, as with [`encode_chunk_body`].
/// - The writer computes the checksum or hash, of the block alone.
/// - SIMD blocks take the options `opts`, which must be in range.
pub(crate) fn encode_chunk_body_dict(
    dst: &mut Vec<u8>,
    start: usize,
    src: &[u8],
    dict: &Dict,
    level: Level,
    opts: &EncodeOptions,
) -> Result<(usize, ChunkBlock), Error> {
    let cl = dict.content_size();
    debug_assert!(
        src[..cl] == *dict.content().bytes(),
        "no content before the block"
    );
    if level.is_simd() {
        let n = crate::dict::encode::encode_simd_chunk(dict, dst, start, src, level, opts)?;
        return Ok((n, ChunkBlock::Simd));
    }
    if let Some(n) = crate::dict::encode::encode_minlz_chunk(dict, dst, start, src, level) {
        return Ok((n, ChunkBlock::MinLz));
    }
    let n = encode_chunk_body(dst, start, &src[cl..], level, opts)?;
    Ok((n, ChunkBlock::MinLz))
}

/// Writes `src` to `dst` as `varint(len) + body` at the classic levels, or as a SIMD block with
/// the options `opts`, and returns its size, or 0 if it doesn't compress into `dst` less its last
/// [`ENCODE_SLACK`] bytes.
fn encode_body(dst: &mut [u8], src: &[u8], level: Level, opts: &EncodeOptions) -> usize {
    let room = dst.len() - ENCODE_SLACK;
    let encode_block = match level {
        Level::SuperFast => encode_l0::encode_block,
        Level::Fastest => encode_l1::encode_block,
        Level::Balanced => encode_l2::encode_block,
        Level::Smallest => encode_l3::encode_block,
        Level::Ultra => encode_ultra::encode_block,
        Level::SuperFastSimd
        | Level::FastestSimd
        | Level::BalancedSimd
        | Level::SmallestSimd
        | Level::UltraSimd
        | Level::SuperFastSimdDelta
        | Level::FastestSimdDelta
        | Level::BalancedSimdDelta => {
            return simd::encode_block_simd(&mut dst[..room], src, level.into(), opts);
        }
    };
    let h = format::put_uvarint_at(dst, src.len() as u64);
    let n = encode_block(&mut dst[h..], src);
    if n > 0 && h + n <= room { h + n } else { 0 }
}

/// Encodes the block after the content of d in buf at a classic level to dst, which has room for
/// the block plus 2 + [`ENCODE_SLACK`] bytes, as a block of type 5 if the level takes entries of
/// the phrase book of d (`Dict::uses_phrases`), else of type 3. It returns the size, or 0 if the
/// encoder gives up, and whether the block has entries. The dictionary levels of Go's
/// `encodeMinLZBlock`.
pub(crate) fn encode_dict_block<S: Sink>(
    dst: &mut [u8],
    buf: &[u8],
    d: &Dict,
    level: Level,
) -> (usize, bool) {
    let t5 = d.uses_phrases(level);
    match level {
        Level::Fastest if t5 => encode_phrase::encode_block5::<S>(dst, buf, d),
        Level::Balanced if t5 => encode_phrase::encode_better5::<S>(dst, buf, d),
        Level::SuperFast => (encode_l0::encode_dict(dst, buf, d), false),
        Level::Fastest => (encode_l1::encode_dict(dst, buf, d), false),
        Level::Balanced => (encode_l2::encode_dict(dst, buf, d), false),
        Level::Smallest => encode_l3::encode_dict::<S>(dst, buf, d),
        Level::Ultra => encode_ultra::encode_dict::<S>(dst, buf, d),
        _ => unreachable!("{level:?} is a SIMD level"),
    }
}

/// Gets what the encoders do with a block after the content of a dictionary, for the dictionary
/// builder: the entries of the phrase book that they copy, the copies and repeats that they write,
/// in block order, and the streams of SIMD blocks. Go's `dictSink`, whose sites these are. The
/// encoders of blocks of type 5 report entries and copies, but Fastest's no copies, and Smallest
/// and Ultra report copies also in blocks of type 3; the SIMD encoder reports all three. The
/// encoders are generic over it, and call it only if [`Sink::ON`]: `()` takes nothing, so they
/// compile as without one. A sink is a type, not a value, so that closures of the encoders
/// capture nothing more; the builder's keeps what it gets per thread.
pub(crate) trait Sink {
    /// Whether the sink takes anything.
    const ON: bool = false;

    /// Gets an operation that copies entry idx of the phrase book.
    fn entry(_idx: usize) {}

    /// Gets a copy, or a repeat of the offset before, of n bytes at offset off that starts at
    /// pos in the block. Copies from the content start before the block, at pos - off < 0.
    fn copy(_pos: usize, _n: usize, _off: usize, _repeat: bool) {}

    /// Reports whether the sink takes copies, which makes the SIMD parsers emit each match as
    /// operations of its own (Go's `e.copies`).
    fn copies() -> bool {
        false
    }

    /// Gets a stream of a SIMD block that put can code: its layout, the counts of its values, the
    /// mode put chose and the bytes it stored, the data and a new table, and the settings put
    /// chose with: the encoder's fast_code, table bits and lit_save (Go's `add`).
    #[allow(clippy::too_many_arguments)]
    fn stream(
        _layout: usize,
        _h: &[u64],
        _mode: usize,
        _size: usize,
        _fast_code: usize,
        _table_bits: usize,
        _lit_save: u32,
    ) {
    }

    /// Starts a parse that the block may not take, LevelUltraSimd's fallback: what the sink gets
    /// until [`Sink::join`] is kept apart.
    fn fork() {}

    /// Ends the parse that [`Sink::fork`] started: what the sink got in it replaces what it had
    /// if keep, else it is dropped.
    fn join(_keep: bool) {}
}

impl Sink for () {}

/// Decodes a MinLZ stream-chunk body (`varint(dlen) + body`) to `buf[start..]`, and returns its
/// decoded size. As [`decode_into`], it keeps the bytes `buf` holds past the output, and on error
/// its length.
///
/// # Panics
/// If `buf` is shorter than `start`.
pub(crate) fn decode_chunk_body_into(
    buf: &mut Vec<u8>,
    start: usize,
    body: &[u8],
) -> Result<usize, Error> {
    assert!(buf.len() >= start);
    let (dlen, compressed) = split_chunk_body(body)?;
    let end = start + dlen;
    buf.reserve(end.saturating_sub(buf.len()));
    // SAFETY: `buf` has room for `end` bytes, and the decoder fills `buf[start..end]` on
    // success, so `buf[..end]` is initialised then.
    unsafe {
        decode::minlz_decode(buf.as_mut_ptr().add(start), dlen, compressed)?;
        if buf.len() < end {
            buf.set_len(end);
        }
    }
    Ok(dlen)
}

/// Decodes a MinLZ stream-chunk body to `dst`, which has its decoded size.
///
/// # Panics
/// If `dst` doesn't have the decoded size.
pub(crate) fn decode_chunk_body_to(dst: &mut [u8], body: &[u8]) -> Result<(), Error> {
    let (dlen, compressed) = split_chunk_body(body)?;
    assert_eq!(dst.len(), dlen);
    // SAFETY: `dst` has `dlen` writable bytes.
    unsafe { decode::minlz_decode(dst.as_mut_ptr(), dlen, compressed) }
}

/// Split a chunk body into `dlen` and the compressed bytes.  Unlike a
/// standalone block, a chunk has no `dlen == 0` literal form (incompressible
/// data goes in a 0x01 chunk), and its compressed bytes never exceed `dlen`
/// (SPEC §4.4/§4.5; Go's reader rejects both).
fn split_chunk_body(body: &[u8]) -> Result<(usize, &[u8]), Error> {
    let (v, n) = format::get_uvarint(body).ok_or(Error::Corrupt("bad chunk length varint"))?;
    if v >> 24 != 0 {
        return Err(Error::Corrupt("chunk decoded length exceeds 24 bits"));
    }
    if v > MAX_BLOCK_SIZE as u64 {
        return Err(Error::TooLarge);
    }
    let (dlen, compressed) = (v as usize, &body[n..]);
    if dlen == 0 {
        return Err(Error::Corrupt("zero decoded length in chunk"));
    }
    if dlen < compressed.len() {
        return Err(Error::Corrupt("compressed larger than decoded size"));
    }
    Ok((dlen, compressed))
}

/// Port of Go's `overlapTailBlock`: a block ending in an overlapping copy,
/// with its exact expected output. The tests and the benches use it.
#[cfg(any(test, feature = "unstable-internals"))]
#[doc(hidden)]
pub fn overlap_tail_block(offset: usize, length: usize, trailing: usize) -> (Vec<u8>, Vec<u8>) {
    // A preceding match keeps even short final copies smaller than raw input.
    const PREFIX_MATCH: usize = 64;
    let literal: Vec<u8> = (0..offset).map(|i| (i * 173 + i / 97) as u8).collect();
    let head = offset + PREFIX_MATCH + length;
    let mut want: Vec<u8> = (0..head).map(|i| literal[i % offset]).collect();
    want.extend((0..trailing).map(|i| (i * 29 + 7) as u8));
    let mut payload = vec![0u8; max_encoded_len(want.len()).unwrap() + 16];
    let mut n = emit::emit_literal(&mut payload, &literal);
    n += emit::emit_copy(&mut payload[n..], offset, PREFIX_MATCH);
    n += emit::emit_copy(&mut payload[n..], offset, length);
    if trailing != 0 {
        n += emit::emit_literal(&mut payload[n..], &want[head..]);
    }
    let mut encoded = vec![0];
    format::put_uvarint(&mut encoded, want.len() as u64);
    encoded.extend_from_slice(&payload[..n]);
    (encoded, want)
}

#[cfg(test)]
mod dict_tests;
#[cfg(test)]
mod opts_tests;
#[cfg(test)]
mod tests;
