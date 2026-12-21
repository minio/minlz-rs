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

//! Error type returned by the streaming [`Reader`](super::Reader) and
//! [`Writer`](super::Writer).

use std::io;

use crate::Error as BlockError;

/// Error raised by the MinLZ stream codec.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Error {
    /// The stream is structurally malformed (bad chunk header, truncated
    /// chunk, invalid stream identifier, etc.).  Equivalent to Go `ErrCorrupt`.
    Corrupt,
    /// A chunk's checksum did not match its contents: the masked CRC32C, or
    /// the XXH3-64 hash of a SIMD chunk.  Equivalent to Go `ErrCRC`.
    Crc,
    /// A block's declared or actual uncompressed size, with the content of its dictionary,
    /// exceeds the configured [`max_block_size`](super::ReaderBuilder::max_block_size), or the
    /// output of [`append_to`](super::Reader::append_to) or
    /// [`append_decompressed`](super::append_decompressed) would exceed its maximum.
    /// Equivalent to Go `ErrTooLarge`.
    TooLarge,
    /// The stream uses a feature the reader cannot handle: a reserved
    /// non-skippable chunk, an unknown stream magic (Snappy/S2 fallback
    /// is not implemented in this crate), or a stream identifier of a
    /// later version: longer than this version reads, or with extension
    /// flags it doesn't know. Equivalent to Go `ErrUnsupported`.
    Unsupported,
    /// A block-codec error bubbled up while decoding.
    Block(BlockError),
    /// A builder was given an invalid option (block size, padding, user chunk id). The `build`
    /// methods return it inside an [`io::ErrorKind::InvalidInput`] error; carries a short,
    /// stable reason for diagnostics — do not match on its exact text.
    Config(&'static str),
    /// The stream names a dictionary by its ID (chunk 0x22) that the reader wasn't given
    /// (`SPEC_DICT.md` 3.2). The reader stops at the chunk that names it. It is not an error in
    /// the stream, so its [`io::Error`] has the kind [`io::ErrorKind::NotFound`].
    /// Equivalent to Go `DictMissingError`.
    DictMissing(u64),
    /// A dictionary that the stream embeds (chunk 0x21) is larger than
    /// [`max_dict_size`](super::ReaderBuilder::max_dict_size). Go returns `ErrTooLarge`.
    DictTooLarge,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Corrupt => f.write_str("minlz: corrupt stream"),
            Error::Crc => f.write_str("minlz: CRC mismatch"),
            Error::TooLarge => f.write_str("minlz: block too large"),
            Error::DictTooLarge => f.write_str("minlz: dictionary too large"),
            Error::Unsupported => f.write_str("minlz: unsupported chunk or stream"),
            Error::Block(e) => write!(f, "minlz: block decode failed: {e}"),
            Error::Config(m) => write!(f, "minlz: invalid configuration: {m}"),
            Error::DictMissing(id) => {
                write!(
                    f,
                    "minlz: dictionary {} missing",
                    crate::dict::IdDisplay(*id)
                )
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Block(e) => Some(e),
            _ => None,
        }
    }
}

impl From<BlockError> for Error {
    fn from(e: BlockError) -> Self {
        Error::Block(e)
    }
}

impl From<Error> for io::Error {
    fn from(e: Error) -> io::Error {
        match e {
            cfg @ Error::Config(_) => io::Error::new(io::ErrorKind::InvalidInput, cfg),
            missing @ Error::DictMissing(_) => io::Error::new(io::ErrorKind::NotFound, missing),
            other => io::Error::new(io::ErrorKind::InvalidData, other),
        }
    }
}

/// Specialized [`Result`] type for stream operations.
pub(crate) type Result<T> = io::Result<T>;
