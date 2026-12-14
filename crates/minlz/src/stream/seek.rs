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

//! Random-access reader: `ReadSeeker<R>` for `R: Read + Seek`.
//!
//! Mirrors Go `reader.go:ReadSeeker`.  Uses the [`Index`](crate::index::Index)
//! to translate uncompressed offsets into compressed file offsets, then
//! drives the existing [`Reader`] over the seeked position.

use std::io::{self, BufRead, Read, Seek, SeekFrom};

use crate::index::{
    CHUNK_TYPE_INDEX, CHUNK_TYPE_INDEX_DICT, Index, LEGACY_INDEX_CHUNK, restore_index_headers,
};

use super::Reader;

/// Header expected at offset 4 of a fully-framed `0x40` / `0x99` index
/// chunk.  Used by [`looks_like_full_index_chunk`] to disambiguate
/// between the full chunk and the bare form from
/// [`crate::index::remove_index_headers`].
const INDEX_HEADER: &[u8; 6] = b"s2idx\x00";
/// The header of a fully-framed `0x41` index chunk (`SPEC_DICT.md` 3.4).
const INDEX_DICT_HEADER: &[u8; 6] = b"mZIDx\x00";

/// Random-access wrapper around a [`Reader`].
///
/// Construct via [`ReadSeeker::new`] or [`ReadSeeker::with_index`].  The underlying input must implement
/// both [`Read`] and [`Seek`].  An index is required — either passed in as
/// bytes or loaded from the end of the stream on construction.
/// A seek through the index skips the target stream's identifier, so until
/// the next identifier SIMD chunks and blocks up to
/// [`ReaderBuilder::max_block_size`](super::ReaderBuilder::max_block_size)
/// are accepted, and the stream size in the next EOF chunk is only checked
/// to lie between the size decoded from the index entry to there and the
/// uncompressed offset there.
///
/// `ReadSeeker` implements [`Read`] (forwarded to the inner reader) and
/// [`Seek`] (interpreted as uncompressed offsets, never compressed).  See
/// [`ReadSeeker::read_at`] for the [`std::io::Read`] + offset hybrid.
///
/// # Example
///
/// Read one line from the middle of a stream. The reader decodes the first block of the stream on
/// the first seek, and then the block that holds the line. It skips the blocks in between without
/// decoding them.
///
/// ```
/// use std::io::{Cursor, Write};
///
/// use minlz::stream::{ReadSeeker, Reader, WriterBuilder};
///
/// // 100,000 lines of 13 bytes: "line 0000000\n", "line 0000001\n", ...
/// let text: String = (0..100_000).map(|i| format!("line {i:07}\n")).collect();
///
/// // `append_index` writes the index at the end of the stream.
/// let mut w = WriterBuilder::new().block_size(64 << 10).append_index().build(Vec::new())?;
/// w.write_all(text.as_bytes())?;
/// let stream = w.finish()?;
///
/// // `ReadSeeker::new` loads the index from the end of the stream.
/// let mut rs = ReadSeeker::new(Reader::new(Cursor::new(stream)))?;
/// let mut line = [0; 13];
/// rs.read_exact_at(&mut line, 70_000 * 13)?;
/// assert_eq!(&line, b"line 0070000\n");
/// # Ok::<(), std::io::Error>(())
/// ```
pub struct ReadSeeker<R: Read + Seek> {
    reader: Reader<R>,
    index: Index,
}

impl<R: Read + Seek> ReadSeeker<R> {
    /// Wrap `reader` with seek support, loading the index from the end of the underlying source
    /// via [`Index::load_stream`]. The source's seek position before the call is preserved.
    pub fn new(mut reader: Reader<R>) -> io::Result<Self> {
        let mut index = Index::default();
        let pos = reader.r.stream_position()?;
        let res = index.load_stream(&mut reader.r);
        // Always restore the underlying position before propagating.
        let restore = reader.r.seek(SeekFrom::Start(pos));
        res?;
        restore?;
        Ok(Self { reader, index })
    }

    /// Wrap `reader` with seek support, using a separately stored index.
    ///
    /// `index_bytes` accepts two shapes, detected by the chunk-type byte and the header at
    /// offset 4:
    ///
    /// * The full `0x40` chunk (or legacy `0x99` chunk, or `0x41` chunk that lists streams) as
    ///   emitted by
    ///   [`crate::stream::Writer::close_index`] /
    ///   [`crate::stream::Writer::finish`] with `append_index()` /
    ///   [`crate::index::Index::append_to`].
    /// * The compact "bare" form returned by
    ///   [`crate::index::remove_index_headers`] — this is the same chunk
    ///   minus the 4-byte chunk header, the `"s2idx\x00"` header, the
    ///   stored 4-byte size, and the `"\x00xdi2s"` trailer (~20 bytes
    ///   smaller).  Useful for sidecar storage.
    pub fn with_index(reader: Reader<R>, index_bytes: &[u8]) -> io::Result<Self> {
        let mut index = Index::default();
        if looks_like_full_index_chunk(index_bytes) {
            index.load(index_bytes)?;
        } else {
            // Bare form — wrap it back into a full chunk and parse.
            let restored = restore_index_headers(index_bytes);
            if restored.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "minlz: empty index payload",
                ));
            }
            index.load(&restored)?;
        }
        Ok(Self { reader, index })
    }

    /// Borrow the loaded index (e.g. for tooling / JSON dump).
    pub fn index(&self) -> &Index {
        &self.index
    }

    /// Borrow the underlying source.
    pub fn get_ref(&self) -> &R {
        self.reader.get_ref()
    }

    /// Mutably borrow the underlying source. Reading from or seeking it directly desynchronizes
    /// the reader.
    pub fn get_mut(&mut self) -> &mut R {
        self.reader.get_mut()
    }

    /// Unwrap the underlying source. Decoded data not yet read is lost.
    pub fn into_inner(self) -> R {
        self.reader.into_inner()
    }

    fn seek_uncompressed(&mut self, pos: SeekFrom) -> io::Result<u64> {
        if let Some(e) = self.reader.err.as_ref() {
            // Reset on EOF only — caller can re-seek past EOF and retry.
            if e.kind() != io::ErrorKind::UnexpectedEof {
                return Err(clone_io_err(e));
            }
            self.reader.err = None;
        }

        // Offsets are `u64`, but seek arithmetic is done in `i64` so that
        // negative `End`/`Current` deltas and "before start" are detectable.
        // Convert with `i64::try_from` so a total/offset beyond `i64::MAX`
        // errors instead of silently wrapping negative.
        let to_i64 = |v: u64| {
            i64::try_from(v).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, "offset exceeds i64 seek range")
            })
        };
        let abs_off = match pos {
            SeekFrom::Start(o) => to_i64(o)?,
            SeekFrom::Current(d) => to_i64(self.reader.current_offset())?
                .checked_add(d)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek overflow"))?,
            SeekFrom::End(d) => {
                let total = self.index.total_uncompressed().ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::Unsupported,
                        "seek from end requires known total_uncompressed",
                    )
                })?;
                to_i64(total)?
                    .checked_add(d)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek overflow"))?
            }
        };
        if abs_off < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "seek before start of file",
            ));
        }
        // The target is now known non-negative; carry it as `u64` so block
        // and index offsets stay in their native type (no i64 round-trips
        // that could wrap for offsets above `i64::MAX`).
        let abs_off = abs_off as u64;
        // Past-end is an error (the infallible `Index::find` would otherwise
        // clamp to the last block). Only enforceable when the total is known.
        if let Some(total) = self.index.total_uncompressed()
            && abs_off > total
        {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
        }

        // Ensure the reader has consumed the stream identifier so that
        // subsequent partial-block reads pass the header check.  See Go
        // `reader.go:1403-1413`.  Empty-buffer `Read::read` short-circuits
        // in the Rust impl, so use `BufRead::fill_buf` to actually drive
        // the chunk dispatch.
        if !self.reader.header_read {
            self.reader.r.seek(SeekFrom::Start(0))?;
            // Offsets count from the first stream, so restart the count at its start.
            self.reader.block_start = 0;
            self.reader.stream_start = 0..=0;
            self.reader.decoded.clear();
            self.reader.decoded_pos = 0;
            self.reader.dict = None;
            self.reader.want_dict = false;
            let _ = self.reader.fill_buf()?;
        }

        // Fast path: in current buffer.
        let block_start = self.reader.block_start;
        let block_end = block_start + self.reader.decoded.len() as u64;
        if abs_off >= block_start && abs_off < block_end {
            self.reader.decoded_pos = (abs_off - block_start) as usize;
            return Ok(abs_off);
        }

        // Slow path: index lookup (infallible; returns the entry at or before).
        let entry = self.index.find(abs_off);
        let c_off = entry.compressed;
        let u_off = entry.uncompressed;

        self.reader.r.seek(SeekFrom::Start(c_off))?;
        // The jump skips the identifier of the target stream, which may differ from the last one
        // read: accept what any identifier allows.  The hash still verifies SIMD chunks.  The
        // stream starts somewhere up to the target.
        self.reader.simd = true;
        self.reader.max_block = self.reader.max_block_user;
        self.reader.stream_start = 0..=u_off;
        // Until the next identifier there is no dictionary, so blocks that use one are corrupt
        // (`SPEC_DICT.md` 3.4: entries of a 0x40 index).
        self.reader.dict = None;
        self.reader.want_dict = false;
        // Hard-reset block state: clearing the decoded buffer makes the
        // next data chunk's `block_start += decoded.len()` a no-op, so
        // block_start at the new chunk equals u_off as desired.
        self.reader.decoded.clear();
        self.reader.decoded_pos = 0;
        self.reader.block_start = u_off;

        if u_off < abs_off {
            self.reader.skip(abs_off - u_off)?;
        }
        debug_assert!(u_off <= abs_off);

        Ok(abs_off)
    }

    /// Read up to `p.len()` bytes starting at uncompressed `offset`.
    ///
    /// Loops over internal `Read` calls until `p` is full, end-of-stream
    /// is reached, or an error occurs:
    ///
    /// * **Full fill:** returns `Ok(p.len())`.
    /// * **End of stream before `p` is full:** returns `Ok(n)` with
    ///   `n < p.len()`.  The first `n` bytes of `p` contain valid data;
    ///   the rest is unspecified.  Callers MUST treat `n < p.len()` as
    ///   EOF — matches `std::os::unix::fs::FileExt::read_at`'s
    ///   short-read contract.
    /// * **I/O / decode error:** returns `Err(e)`.  Any bytes already
    ///   written to `p` are lost.  Use [`Self::read_exact_at`] if you
    ///   need a fill-or-error contract that mirrors
    ///   [`Read::read_exact`].
    ///
    /// Side effect: after the call returns, the underlying [`Reader`]
    /// is positioned at `offset + n` — subsequent [`Read::read`] calls
    /// continue from there.  Mirrors Go's documented behavior, but
    /// Rust uses `&mut self` instead of Go's runtime mutex because the
    /// borrow checker provides the same serialization at compile time.
    /// Callers needing parallel random access open multiple
    /// `ReadSeeker`s over independent file handles.
    pub fn read_at(&mut self, p: &mut [u8], offset: u64) -> io::Result<usize> {
        self.seek_uncompressed(SeekFrom::Start(offset))?;
        let mut n = 0;
        while n < p.len() {
            match self.reader.read(&mut p[n..]) {
                Ok(0) => return Ok(n), // EOF — partial fill is the signal.
                Ok(k) => n += k,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(n)
    }

    /// Like [`Self::read_at`] but errors with
    /// [`io::ErrorKind::UnexpectedEof`] if the stream ends before `p`
    /// is filled.  Matches [`Read::read_exact`]'s contract — on error,
    /// the bytes already written to `p` are unspecified.
    pub fn read_exact_at(&mut self, p: &mut [u8], offset: u64) -> io::Result<()> {
        let n = self.read_at(p, offset)?;
        if n < p.len() {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
        }
        Ok(())
    }
}

impl<R: Read + Seek> Read for ReadSeeker<R> {
    fn read(&mut self, p: &mut [u8]) -> io::Result<usize> {
        self.reader.read(p)
    }
}

impl<R: Read + Seek> Seek for ReadSeeker<R> {
    /// Seek by uncompressed offset.  Returns the absolute offset reached.
    ///
    /// * [`SeekFrom::Start`] — absolute uncompressed offset.
    /// * [`SeekFrom::Current`] — relative to the next byte that
    ///   [`Read::read`] would return.
    /// * [`SeekFrom::End`] — relative to `index.total_uncompressed`;
    ///   requires the latter to be known (not `-1`).
    ///
    /// Fast path: when the target lands inside the currently-decoded
    /// block, no underlying I/O is performed — the read position is
    /// adjusted in place.
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.seek_uncompressed(pos)
    }
}

fn clone_io_err(e: &io::Error) -> io::Error {
    io::Error::new(e.kind(), e.to_string())
}

/// Returns `true` if `b` carries the chunk-header byte (0x40 or 0x99)
/// and the canonical `s2idx\x00` header at offset 4, or 0x41 and its
/// `mZIDx\x00` header — i.e. it's the fully-framed index chunk rather
/// than the bare form.
fn looks_like_full_index_chunk(b: &[u8]) -> bool {
    if b.len() < 4 + INDEX_HEADER.len() {
        return false;
    }
    let header = match b[0] {
        CHUNK_TYPE_INDEX | LEGACY_INDEX_CHUNK => INDEX_HEADER,
        CHUNK_TYPE_INDEX_DICT => INDEX_DICT_HEADER,
        _ => return false,
    };
    &b[4..4 + header.len()] == header.as_slice()
}
