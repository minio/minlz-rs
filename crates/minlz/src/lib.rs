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

//! MinLZ: fast LZ77-style block and stream compression.
//!
//! Implements the MinLZ v1.2 specification: the v1.0 block and stream
//! formats, SIMD blocks (v1.1) and dictionaries (v1.2).  See [`SPEC.md`]
//! §1–§4, [`SPEC_SIMD.md`] and [`SPEC_DICT.md`] in the repository of the Go
//! implementation (`github.com/minio/minlz`) for the wire format.
//!
//! # Example
//!
//! Compress a file into a stream, and decompress it again:
//!
//! ```no_run
//! use std::fs::File;
//! use std::io;
//!
//! use minlz::stream::{Reader, Writer};
//!
//! // `finish` writes the last block and the end-of-stream marker. Without it,
//! // readers report the stream as corrupt.
//! let mut w = Writer::new(File::create("data.json.mz")?);
//! io::copy(&mut File::open("data.json")?, &mut w)?;
//! w.finish()?;
//!
//! // The reader checks the checksum of every block.
//! let mut r = Reader::new(File::open("data.json.mz")?);
//! io::copy(&mut r, &mut File::create("data.json.copy")?)?;
//! # Ok::<(), io::Error>(())
//! ```
//!
//! # What's here
//!
//! * Block codec — encode at five classic levels ([`Level::SuperFast`],
//!   [`Level::Fastest`], [`Level::Balanced`], [`Level::Smallest`],
//!   [`Level::Ultra`]) or as SIMD blocks at the `*Simd` levels, and a safe
//!   decoder for both.  See [`mod@block`], and [SIMD blocks](block#simd-blocks)
//!   for when the SIMD levels pay off and who can read them.
//! * SIMD decoding with AVX-512 or AVX2 on x86-64 and NEON on aarch64,
//!   picked at runtime by CPU feature detection, with portable code
//!   everywhere else.  The SIMD encoders and both ultra levels write the
//!   same bytes as Go's.
//! * Dictionaries — [`Dict`] gives small blocks of similar data, such as
//!   records, shared data to start from, in blocks and in streams;
//!   [`DictBuilder`](dict::DictBuilder) builds them from samples.  See
//!   [`mod@dict`].
//! * Streaming codec — [`stream::Reader`] / [`stream::Writer`] over any
//!   [`Read`](std::io::Read) / [`Write`](std::io::Write), with a
//!   multi-threaded variant ([`stream::MtWriter`],
//!   [`stream::Reader::decode_concurrent`]).  Each block is checked with
//!   CRC32C, or with XXH3-64 for SIMD blocks (see
//!   [SIMD chunks](stream#simd-chunks)).
//! * Stream index — [`Index`] for random access; built incrementally by
//!   the writer (`append_index()`) or recovered from the tail of an
//!   existing stream.  [`stream::ReadSeeker`] is the seekable reader.
//! * Free functions [`index_stream`], [`remove_index_headers`],
//!   [`restore_index_headers`] for tooling.
//!
//! # What's *not* here
//!
//! LZ4 conversion and the Snappy/S2 fallback decoder paths are explicitly
//! out of scope.  Block search tables (`SPEC.md` §4.13) are not
//! implemented in this crate.
//!
//! [`SPEC.md`]: https://github.com/minio/minlz/blob/main/SPEC.md
//! [`SPEC_SIMD.md`]: https://github.com/minio/minlz/blob/main/SPEC_SIMD.md
//! [`SPEC_DICT.md`]: https://github.com/minio/minlz/blob/main/SPEC_DICT.md
//!
//! # Endianness
//!
//! MinLZ's wire format is little-endian.  The tuned path targets LE
//! hosts (x86_64, aarch64, …) where unaligned 64-bit loads compile to a
//! single `MOVQ` / `LDR`.  Big-endian targets compile and pass tests,
//! but pay a per-load byte-swap and are not in the perf-target matrix.

#![cfg_attr(docsrs, feature(doc_cfg))]
// A compiler warning in a doc example, such as an unused import or an ignored `Result`, fails the
// doctest.
#![doc(test(attr(deny(warnings))))]
#![deny(missing_docs)]

pub mod block;
#[cfg(feature = "unstable-internals")]
#[doc(hidden)]
pub mod cpu;
#[cfg(not(feature = "unstable-internals"))]
mod cpu;
pub mod dict;
mod error;
#[cfg(test)]
mod fuzz_seeds;
#[cfg(test)]
mod guard;
pub mod index;
mod pcg;
#[cfg(feature = "unstable-internals")]
#[doc(hidden)]
pub mod pivco;
#[cfg(not(feature = "unstable-internals"))]
mod pivco;
#[cfg(any(test, feature = "reference"))]
#[doc(hidden)]
pub mod reference;
pub mod stream;
#[cfg(test)]
mod unzip;
#[cfg(feature = "unstable-internals")]
#[doc(hidden)]
pub mod xxh3;
#[cfg(not(feature = "unstable-internals"))]
mod xxh3;

pub use block::{
    EncodeOptions, Level, MAX_BLOCK_SIZE, append_decoded, append_encoded, decode, decoded_len,
    encode, is_minlz, max_encoded_len, try_encode,
};
pub use dict::{Dict, MAX_DICT_CONTENT_SIZE};
pub use error::Error;
pub use index::{
    CHUNK_TYPE_INDEX, CHUNK_TYPE_INDEX_DICT, Index, IndexEntry, OffsetPair, StreamInfo,
    index_stream, remove_index_headers, restore_index_headers,
};

/// A specialized [`Result`] type for MinLZ operations.
pub type Result<T> = core::result::Result<T, Error>;

// Compiles the README's Rust examples as doctests, so they cannot rot. The path only
// resolves in a repo checkout, not in the published crate, so the include is opt-in via
// RUSTDOCFLAGS="--cfg minlz_readme", which CI's doctest step sets.
#[cfg(all(doctest, minlz_readme))]
#[doc = include_str!("../../../README.md")]
pub struct ReadmeDoctests;
