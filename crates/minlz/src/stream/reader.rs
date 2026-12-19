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

//! Streaming reader.
//!
//! Mirrors the single-threaded path of Go's `reader.go:Reader.Read`.
//! Multi-threaded decode is available through
//! [`Reader::decode_concurrent`].  Random access via the stream index is
//! provided by [`super::ReadSeeker`].  Block search tables and the
//! Snappy/S2 fallback decoder paths are out of scope.

use std::io::{self, BufRead, Read};
use std::ops::RangeInclusive;

use crate::Error as BlockError;
use crate::block::{self, simd};

use super::crc::{crc32c_update, mask_crc32c, masked_crc32c};
use super::error::{Error, Result};
use super::format::{
    CHECKSUM_SIZE, CHUNK_HEADER_SIZE, CHUNK_TYPE_EOF, CHUNK_TYPE_MINLZ_COMPRESSED_DATA,
    CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC, CHUNK_TYPE_MINLZ_SIMD, CHUNK_TYPE_STREAM_IDENTIFIER,
    CHUNK_TYPE_UNCOMPRESSED_DATA, MAGIC_BODY, MAGIC_BODY_LEN, MAX_BLOCK_SIZE,
    MAX_NON_SKIPPABLE_CHUNK, MAX_USER_NON_SKIPPABLE_CHUNK, MAX_VARINT_LEN_64,
    MIN_USER_NON_SKIPPABLE_CHUNK, MIN_USER_SKIPPABLE_CHUNK, SIMD_HASH_SIZE, STREAM_FLAG_RESERVED,
    STREAM_FLAG_SIMD, block_size_from_indicator, get_uvarint, read_chunk_len, read_u32_le,
};

/// Callback invoked when a user-defined chunk (`0x80..=0xfd`) is encountered.
///
/// Receives the chunk ID and a slice over the chunk's payload.  Returning an
/// error aborts decoding and surfaces as the next [`Reader::read`] error.
///
/// The slice is borrowed from the reader's internal buffer and must not be
/// retained beyond the callback invocation.
pub type UserChunkCb = Box<dyn FnMut(u8, &[u8]) -> io::Result<()> + Send>;

const USER_CB_COUNT: usize = (MAX_USER_NON_SKIPPABLE_CHUNK - MIN_USER_SKIPPABLE_CHUNK + 1) as usize;

/// Builder for [`Reader`] options.  Use the chained methods to configure, then
/// pass an [`io::Read`] to [`ReaderBuilder::build`].
#[must_use]
pub struct ReaderBuilder {
    max_block_size: usize,
    table_cache_bytes: usize,
    ignore_stream_id: bool,
    ignore_crc: bool,
    callbacks: [Option<UserChunkCb>; USER_CB_COUNT],
    /// A callback was registered for an id outside the user chunk range, reported by `build`.
    bad_callback_id: bool,
}

impl Default for ReaderBuilder {
    fn default() -> Self {
        Self {
            max_block_size: MAX_BLOCK_SIZE,
            table_cache_bytes: 0,
            ignore_stream_id: false,
            ignore_crc: false,
            callbacks: std::array::from_fn(|_| None),
            bad_callback_id: false,
        }
    }
}

impl ReaderBuilder {
    /// Create a new builder with default options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Cap the maximum uncompressed block size the reader will accept.
    ///
    /// Defaults to [`MAX_BLOCK_SIZE`].  Blocks larger than this (as declared
    /// by either the stream identifier or an individual chunk) cause the
    /// reader to return [`Error::TooLarge`]; a chunk longer than any valid
    /// chunk of that block size is [`Error::Corrupt`].
    ///
    /// `n` must be in `(0, MAX_BLOCK_SIZE]`; an out-of-range value is
    /// reported by [`ReaderBuilder::build`].
    pub fn max_block_size(mut self, n: usize) -> Self {
        self.max_block_size = n;
        self
    }

    /// Skip the stream-identifier requirement at the start of the stream.
    ///
    /// Mirrors Go's `ReaderIgnoreStreamIdentifier`.  Also disables EOF
    /// total-size validation.
    /// SIMD chunks are accepted until a stream identifier is read.
    pub fn ignore_stream_id(mut self) -> Self {
        self.ignore_stream_id = true;
        self
    }

    /// Skip CRC32C and XXH3 hash calculation and validation on every chunk.
    /// Faster, but invalid streams may decode to garbage.
    pub fn ignore_crc(mut self) -> Self {
        self.ignore_crc = true;
        self
    }

    /// Bound the compiled SIMD-block Huffman table cache to roughly `max_bytes`.
    ///
    /// Defaults to `0` (disabled). Values below 8 KiB disable caching. Allocated lazily on the
    /// first SIMD chunk and preserved across [`Reader::reset`]. In [`Reader::decode_concurrent`],
    /// the budget is divided evenly across worker threads.
    pub fn table_cache(mut self, max_bytes: usize) -> Self {
        self.table_cache_bytes = max_bytes;
        self
    }

    /// Register a callback for chunks with ID `id`.  `id` must lie in
    /// `0x80..=0xfd`.  Only one callback per ID; later calls overwrite.
    ///
    /// The callback receives `(id, payload)` and returns an [`io::Result`].
    /// An `Err` aborts decoding and is surfaced via the next read.
    /// An `id` outside `0x80..=0xfd` makes [`build`](Self::build) fail.
    ///
    /// # Example
    ///
    /// Store metadata in the stream, beside the data, and read it back:
    ///
    /// ```
    /// use std::io::{Read, Write};
    /// use std::sync::mpsc;
    ///
    /// use minlz::stream::{Reader, ReaderBuilder, Writer};
    ///
    /// // IDs 0x80 to 0xbf are skippable: a reader without a callback for the ID skips the chunk.
    /// const META: u8 = 0x80;
    ///
    /// let mut w = Writer::new(Vec::new());
    /// w.add_user_chunk(META, b"sensor=17")?;
    /// w.write_all(b"21.5 21.7 21.6 21.9")?;
    /// let stream = w.finish()?;
    ///
    /// // The callback must be 'static, so it sends the payload out through a channel.
    /// let (tx, rx) = mpsc::channel();
    /// let mut r = ReaderBuilder::new()
    ///     .user_chunk_callback(META, move |_, payload| {
    ///         let _ = tx.send(payload.to_vec());
    ///         Ok(())
    ///     })
    ///     .build(&stream[..])?;
    /// let mut data = String::new();
    /// r.read_to_string(&mut data)?;
    /// assert_eq!(rx.recv().unwrap(), b"sensor=17");
    ///
    /// // A reader that does not know the metadata reads the same data.
    /// let mut plain = String::new();
    /// Reader::new(&stream[..]).read_to_string(&mut plain)?;
    /// assert_eq!(plain, data);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn user_chunk_callback<F>(mut self, id: u8, cb: F) -> Self
    where
        F: FnMut(u8, &[u8]) -> io::Result<()> + Send + 'static,
    {
        match id.checked_sub(MIN_USER_SKIPPABLE_CHUNK) {
            Some(i) if id <= MAX_USER_NON_SKIPPABLE_CHUNK => {
                self.callbacks[i as usize] = Some(Box::new(cb));
            }
            _ => self.bad_callback_id = true,
        }
        self
    }

    /// Consume the builder and wrap `r` in a [`Reader`].
    ///
    /// # Errors
    /// [`io::ErrorKind::InvalidInput`] carrying an [`Error::Config`] if `max_block_size` is `0` or
    /// exceeds `MAX_BLOCK_SIZE`, or a user chunk callback was registered for an id outside
    /// `0x80..=0xfd`.
    pub fn build<R: Read>(self, r: R) -> io::Result<Reader<R>> {
        if self.bad_callback_id {
            return Err(Error::Config("user chunk callback id must be in 0x80..=0xfd").into());
        }
        if self.max_block_size == 0 || self.max_block_size > MAX_BLOCK_SIZE {
            return Err(Error::Config("max_block_size must be in (0, MAX_BLOCK_SIZE]").into());
        }
        Ok(Reader::with_builder(r, self))
    }
}

/// Streaming reader over a MinLZ-compressed [`Read`] source.
pub struct Reader<R> {
    pub(super) r: R,
    /// Decompressed payload of the current block.
    pub(super) decoded: Vec<u8>,
    /// Read position within `decoded`.
    pub(super) decoded_pos: usize,
    /// Raw chunk-body scratch.
    pub(super) buf: Vec<u8>,
    /// Scratch for skippable / user-chunk bodies (kept separate so user-chunk
    /// callbacks can see the raw bytes without disturbing `buf`).
    pub(super) cb_buf: Vec<u8>,
    /// Uncompressed offset at the start of the *current* `decoded` block, counted from the
    /// first stream, as index offsets are.
    pub(super) block_start: u64,
    /// Configured ceiling — chunks declaring more uncompressed bytes error.
    pub(super) max_block_user: usize,
    /// Negotiated ceiling — `min(max_block_user, indicator-derived value)`.
    pub(super) max_block: usize,
    pub(super) header_read: bool,
    /// The stream identifier allows SIMD chunks.
    pub(super) simd: bool,
    pub(super) expect_eof: bool,
    /// Uncompressed offsets where the current stream may start, which its EOF chunk's size counts
    /// from.  One offset, except after an index jump skipped the stream identifier: the stream
    /// then starts at or before the jump target, so the EOF size is only checked to fit that
    /// range.  That misses extra data no longer than the distance from the stream start to the
    /// target, and missing data no longer than the stream start offset, so none in the first.
    pub(super) stream_start: RangeInclusive<u64>,
    pub(super) ignore_stream_id: bool,
    pub(super) ignore_crc: bool,
    pub(super) table_cache_bytes: usize,
    /// Caller-owned SIMD decoder, allocated lazily only when `table_cache_bytes > 0`.
    pub(super) simd_dec: Option<Box<simd::Decoder>>,
    /// Sticky error.  Once set, every subsequent read returns it.
    pub(super) err: Option<io::Error>,
    pub(super) callbacks: [Option<UserChunkCb>; USER_CB_COUNT],
}

impl<R: Read> Reader<R> {
    /// Create a reader with default options.
    pub fn new(r: R) -> Self {
        ReaderBuilder::new()
            .build(r)
            .expect("default ReaderBuilder options are always valid")
    }

    fn with_builder(r: R, b: ReaderBuilder) -> Self {
        Self {
            r,
            decoded: Vec::new(),
            decoded_pos: 0,
            buf: Vec::new(),
            cb_buf: Vec::new(),
            block_start: 0,
            max_block_user: b.max_block_size,
            max_block: b.max_block_size,
            header_read: b.ignore_stream_id,
            simd: b.ignore_stream_id,
            expect_eof: false,
            stream_start: 0..=0,
            ignore_stream_id: b.ignore_stream_id,
            ignore_crc: b.ignore_crc,
            table_cache_bytes: b.table_cache_bytes,
            simd_dec: None,
            err: None,
            callbacks: b.callbacks,
        }
    }

    /// Drops any cached SIMD-block Huffman tables and releases their backing allocations.
    pub fn clear_table_cache(&mut self) {
        if let Some(d) = self.simd_dec.as_deref_mut() {
            d.clear_table_cache();
        }
    }

    /// Reset the reader to consume from `r`, preserving options and buffers.
    pub fn reset(&mut self, r: R) {
        self.r = r;
        self.decoded.clear();
        self.decoded_pos = 0;
        self.buf.clear();
        self.cb_buf.clear();
        self.block_start = 0;
        self.max_block = self.max_block_user;
        self.header_read = self.ignore_stream_id;
        self.simd = self.ignore_stream_id;
        self.expect_eof = false;
        self.stream_start = 0..=0;
        self.err = None;
    }

    /// Borrow the underlying source.
    pub fn get_ref(&self) -> &R {
        &self.r
    }

    /// Mutably borrow the underlying source. Reading from it directly desynchronizes the reader.
    pub fn get_mut(&mut self) -> &mut R {
        &mut self.r
    }

    /// Unwrap the underlying source. Decoded data not yet read is lost.
    pub fn into_inner(self) -> R {
        self.r
    }

    /// Uncompressed offset at the start of the block currently being drained,
    /// counted from the start of the first of any concatenated streams.
    pub fn block_start(&self) -> u64 {
        self.block_start
    }

    /// Uncompressed offset of the *next* byte that [`Read::read`] will
    /// return.  Equal to `block_start() + decoded_pos`.  Useful for
    /// pairing with index lookups.  Mirrors Go's
    /// `r.blockStart + int64(r.i)` accounting.
    pub fn current_offset(&self) -> u64 {
        self.block_start + self.decoded_pos as u64
    }

    /// Skip forward `n` decoded bytes without producing them.
    ///
    /// Optimized to skip whole blocks without decoding when the block's
    /// uncompressed length fits entirely inside the remaining skip
    /// distance — matches Go `Reader.Skip` (`reader.go:1034`).  CRC is
    /// **not** checked on fully-skipped blocks (matches Go's documented
    /// "CRC is not checked on skipped blocks").  The partial block at
    /// the tail of the skip range still has its CRC verified unless
    /// [`ReaderBuilder::ignore_crc`] is set.
    ///
    /// Skips across concatenated streams, like [`Read::read`].  Returns
    /// [`io::ErrorKind::UnexpectedEof`] if the input ends
    /// before `n` bytes have been skipped.  Subsequent reads after a
    /// failed `skip` continue to surface the sticky error — matches
    /// Go's behavior.
    pub fn skip(&mut self, mut n: u64) -> io::Result<()> {
        if let Some(e) = &self.err {
            return Err(clone_io_err(e));
        }
        while n > 0 {
            // Step 1: drain in-memory buffer.
            let avail = (self.decoded.len() - self.decoded_pos) as u64;
            if avail >= n {
                self.decoded_pos += n as usize;
                return Ok(());
            }
            n -= avail;
            self.decoded_pos = self.decoded.len();

            // Step 2: read next chunk header.
            let mut hdr = [0u8; CHUNK_HEADER_SIZE];
            match read_full_or_eof(&mut self.r, &mut hdr, !self.expect_eof) {
                Ok(ReadOutcome::Eof) => {
                    let e = io::Error::from(io::ErrorKind::UnexpectedEof);
                    let cloned = clone_io_err(&e);
                    self.err = Some(e);
                    return Err(cloned);
                }
                Ok(ReadOutcome::Ok) => {}
                Err(e) => return self.set_io_err(e),
            }
            let chunk_type = hdr[0];
            let chunk_len = read_chunk_len(&hdr[1..]);

            if !self.header_read {
                if chunk_type == CHUNK_TYPE_STREAM_IDENTIFIER {
                    self.header_read = true;
                } else if chunk_type <= MAX_NON_SKIPPABLE_CHUNK && chunk_type != CHUNK_TYPE_EOF {
                    return self.set_err::<()>(Error::Corrupt);
                }
            }

            let res: Result<()> = match chunk_type {
                CHUNK_TYPE_MINLZ_COMPRESSED_DATA | CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC => {
                    self.skip_compressed_or_decode(chunk_type, chunk_len, &mut n)
                }
                CHUNK_TYPE_MINLZ_SIMD => self.skip_simd_or_decode(chunk_len, &mut n),
                CHUNK_TYPE_UNCOMPRESSED_DATA => self.skip_uncompressed_or_decode(chunk_len, &mut n),
                // A concatenated stream may follow; the next header read
                // reports UnexpectedEof if none does.
                CHUNK_TYPE_EOF => self.handle_eof_chunk(chunk_len),
                CHUNK_TYPE_STREAM_IDENTIFIER => self.handle_stream_identifier(chunk_len),
                t if t <= MAX_NON_SKIPPABLE_CHUNK => Err(Error::Unsupported.into()),
                _ => self.handle_skippable(chunk_type, chunk_len),
            };
            if let Err(e) = res {
                return self.set_io_err::<()>(e);
            }
        }
        Ok(())
    }

    /// Compressed data chunk dispatch for [`Reader::skip`].  If the
    /// chunk's uncompressed length is ≤ the remaining skip distance,
    /// the body is read and discarded (no decode, no CRC).  Otherwise
    /// the chunk is decoded into `self.decoded` and `decoded_pos` is
    /// set so the *next* [`Read`] returns bytes from `block_start + n`.
    fn skip_compressed_or_decode(
        &mut self,
        chunk_type: u8,
        chunk_len: usize,
        n: &mut u64,
    ) -> Result<()> {
        if chunk_len < CHECKSUM_SIZE {
            return Err(Error::Corrupt.into());
        }
        self.ensure_buf(chunk_len)?;
        read_exact_or_corrupt(&mut self.r, &mut self.buf[..chunk_len])?;
        let checksum = read_u32_le(&self.buf[..CHECKSUM_SIZE]);
        let body = &self.buf[CHECKSUM_SIZE..chunk_len];
        let (dlen, _) = min_lz_chunk_len(body)?;
        if dlen > self.max_block {
            return Err(Error::TooLarge.into());
        }
        block::decoded_len_chunk_body(body).map_err(Error::Block)?;
        if (dlen as u64) > *n {
            // Need decode for the partial block.
            self.block_start += self.decoded.len() as u64;
            self.decoded.clear();
            block::append_decoded_chunk_body(&mut self.decoded, body).map_err(Error::Block)?;
            if !self.ignore_crc {
                let to_crc: &[u8] = if chunk_type == CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC {
                    strip_dlen_varint(body)?
                } else {
                    &self.decoded[..]
                };
                if masked_crc32c(to_crc) != checksum {
                    return Err(Error::Crc.into());
                }
            }
            self.decoded_pos = *n as usize;
            *n = 0;
        } else {
            // Whole block fits in the skip — drop without decoding.
            self.block_start += self.decoded.len() as u64 + dlen as u64;
            self.decoded.clear();
            self.decoded_pos = 0;
            *n -= dlen as u64;
        }
        Ok(())
    }

    /// SIMD chunk dispatch for [`Reader::skip`], as
    /// [`skip_compressed_or_decode`](Self::skip_compressed_or_decode).
    fn skip_simd_or_decode(&mut self, chunk_len: usize, n: &mut u64) -> Result<()> {
        let (dlen, block) = self.read_simd_chunk(chunk_len)?;
        self.block_start += self.decoded.len() as u64;
        if (dlen as u64) > *n {
            self.decode_simd_chunk(chunk_len, dlen, block)?;
            self.decoded_pos = *n as usize;
            *n = 0;
        } else {
            self.block_start += dlen as u64;
            self.decoded.clear();
            self.decoded_pos = 0;
            *n -= dlen as u64;
        }
        Ok(())
    }

    /// Uncompressed data chunk dispatch for [`Reader::skip`].  Same
    /// shape as the compressed variant but with a 1:1 wire length.
    fn skip_uncompressed_or_decode(&mut self, chunk_len: usize, n: &mut u64) -> Result<()> {
        if chunk_len < CHECKSUM_SIZE || chunk_len > self.max_buf_size() {
            return Err(Error::Corrupt.into());
        }
        let n2 = chunk_len - CHECKSUM_SIZE;
        if n2 > self.max_block {
            return Err(Error::TooLarge.into());
        }
        if (n2 as u64) > *n {
            // Partial — read CRC + body into `decoded` and verify.
            self.block_start += self.decoded.len() as u64;
            self.ensure_buf(CHECKSUM_SIZE)?;
            read_exact_or_corrupt(&mut self.r, &mut self.buf[..CHECKSUM_SIZE])?;
            let checksum = read_u32_le(&self.buf[..CHECKSUM_SIZE]);
            self.decoded.resize(n2, 0);
            read_uncompressed(&mut self.r, &mut self.decoded, checksum, self.ignore_crc)?;
            self.decoded_pos = *n as usize;
            *n = 0;
        } else {
            // Whole chunk is inside the skip — discard CRC + body without
            // verifying.
            self.block_start += self.decoded.len() as u64 + n2 as u64;
            self.decoded.clear();
            self.decoded_pos = 0;
            self.skip_n(chunk_len)?;
            *n -= n2 as u64;
        }
        Ok(())
    }

    /// Drain the rest of the stream into `w` using `threads` worker threads
    /// for parallel block decoding.  Returns the sink and the bytes written to it.
    ///
    /// Must not be mixed with [`Read::read`] / [`std::io::BufRead::fill_buf`]
    /// on the same reader — calling this after consuming bytes via the
    /// single-threaded path returns [`io::ErrorKind::InvalidInput`].
    /// An error from decoding or writing is sticky: later reads return it too.
    ///
    /// `threads == 0` uses the host's available parallelism. `1` still spins up the MT pipeline
    /// (one worker); use [`Read::read`] for the lowest-overhead single-threaded path.
    ///
    /// The buffers of each thread are sized for the largest block the reader
    /// accepts, [`ReaderBuilder::max_block_size`] until it has read a stream
    /// identifier. Setting that to the stream's block size uses less memory
    /// with small blocks.
    ///
    /// `w` is written from a scoped thread, so it may be borrowed, such as `&mut Vec<u8>`.
    ///
    /// # Example
    ///
    /// Decompress a file on all cores:
    ///
    /// ```no_run
    /// use std::fs::File;
    ///
    /// use minlz::stream::Reader;
    ///
    /// let mut r = Reader::new(File::open("logs.mz")?);
    /// let done = r.decode_concurrent(File::create("logs.txt")?, 0)?;
    /// println!("decompressed {} bytes", done.bytes_written);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn decode_concurrent<W>(
        &mut self,
        w: W,
        threads: usize,
    ) -> io::Result<super::ConcurrentDecode<W>>
    where
        W: io::Write + Send,
    {
        let threads = super::worker_count(threads);
        if self.decoded_pos < self.decoded.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "decode_concurrent called after Read",
            ));
        }
        if let Some(err) = &self.err {
            return Err(clone_io_err(err));
        }
        super::mt_reader::decode_concurrent_into(self, w, threads).or_else(|e| self.set_io_err(e))
    }
}

impl<R: Read> Reader<R> {
    /// Make sure `self.decoded` has unread bytes available, or report that
    /// the stream has ended gracefully.  Returns `Ok(true)` if data is now
    /// queued in `decoded`, `Ok(false)` on clean EOF, `Err` on failure.
    fn fill_decoded(&mut self) -> io::Result<bool> {
        loop {
            if self.decoded_pos < self.decoded.len() {
                return Ok(true);
            }
            let mut hdr = [0u8; CHUNK_HEADER_SIZE];
            match read_full_or_eof(&mut self.r, &mut hdr, !self.expect_eof) {
                Ok(ReadOutcome::Eof) => return Ok(false),
                Ok(ReadOutcome::Ok) => {}
                Err(e) => return self.set_io_err(e),
            }
            let chunk_type = hdr[0];
            let chunk_len = read_chunk_len(&hdr[1..]);

            if !self.header_read {
                if chunk_type == CHUNK_TYPE_STREAM_IDENTIFIER {
                    self.header_read = true;
                } else if chunk_type <= MAX_NON_SKIPPABLE_CHUNK && chunk_type != CHUNK_TYPE_EOF {
                    return self.set_err::<()>(Error::Corrupt).map(|_| false);
                }
            }

            let res: Result<()> = match chunk_type {
                CHUNK_TYPE_MINLZ_COMPRESSED_DATA | CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC => {
                    self.handle_compressed_chunk(chunk_type, chunk_len)
                }
                CHUNK_TYPE_MINLZ_SIMD => self.handle_simd_chunk(chunk_len),
                CHUNK_TYPE_UNCOMPRESSED_DATA => self.handle_uncompressed_chunk(chunk_len),
                CHUNK_TYPE_EOF => self.handle_eof_chunk(chunk_len),
                CHUNK_TYPE_STREAM_IDENTIFIER => self.handle_stream_identifier(chunk_len),
                t if t <= MAX_NON_SKIPPABLE_CHUNK => Err(Error::Unsupported.into()),
                _ => self.handle_skippable(chunk_type, chunk_len),
            };
            if let Err(e) = res {
                return self.set_io_err::<()>(e).map(|_| false);
            }
            // Else loop: either decoded was populated (top-of-loop returns
            // Ok(true)) or this was a metadata chunk and we read another.
        }
    }
}

impl<R: Read> Read for Reader<R> {
    fn read(&mut self, p: &mut [u8]) -> io::Result<usize> {
        if let Some(err) = &self.err {
            return Err(clone_io_err(err));
        }
        if p.is_empty() {
            return Ok(0);
        }
        if !self.fill_decoded()? {
            return Ok(0);
        }
        let n = (self.decoded.len() - self.decoded_pos).min(p.len());
        p[..n].copy_from_slice(&self.decoded[self.decoded_pos..self.decoded_pos + n]);
        self.decoded_pos += n;
        Ok(n)
    }
}

impl<R: Read> BufRead for Reader<R> {
    /// Returns a borrowed slice over the next chunk of decoded bytes.  The
    /// slice can be longer than any per-call buffer the user might pass to
    /// [`Read::read`], so `io::copy` can stream a whole block (up to
    /// `block_size`) without an intermediate memcpy.
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if let Some(err) = &self.err {
            return Err(clone_io_err(err));
        }
        if !self.fill_decoded()? {
            return Ok(&[]);
        }
        Ok(&self.decoded[self.decoded_pos..])
    }

    fn consume(&mut self, amt: usize) {
        let available = self.decoded.len() - self.decoded_pos;
        let amt = amt.min(available);
        self.decoded_pos += amt;
    }
}

// -------------------- chunk handlers --------------------

impl<R: Read> Reader<R> {
    fn handle_compressed_chunk(&mut self, chunk_type: u8, chunk_len: usize) -> Result<()> {
        if chunk_len < CHECKSUM_SIZE {
            return Err(Error::Corrupt.into());
        }
        self.block_start += self.decoded.len() as u64;
        self.ensure_buf(chunk_len)?;
        read_exact_or_corrupt(&mut self.r, &mut self.buf[..chunk_len])?;
        let checksum = read_u32_le(&self.buf[..CHECKSUM_SIZE]);
        let body = &self.buf[CHECKSUM_SIZE..chunk_len];

        // Body wire format is `[varint(dlen), compressed]` — the leading
        // `0` marker is only present in the standalone block format.
        let (dlen, _) = min_lz_chunk_len(body)?;
        if dlen > self.max_block {
            return Err(Error::TooLarge.into());
        }
        self.decoded.clear();
        block::append_decoded_chunk_body(&mut self.decoded, body).map_err(Error::Block)?;
        debug_assert_eq!(self.decoded.len(), dlen);

        if !self.ignore_crc {
            let to_crc: &[u8] = if chunk_type == CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC {
                // CRC for 0x03 chunks is over the compressed body, *after*
                // stripping the dlen varint.  Mirror `Go reader.go:343`.
                strip_dlen_varint(body)?
            } else {
                &self.decoded[..]
            };
            if masked_crc32c(to_crc) != checksum {
                return Err(Error::Crc.into());
            }
        }
        self.decoded_pos = 0;
        Ok(())
    }

    fn handle_simd_chunk(&mut self, chunk_len: usize) -> Result<()> {
        self.block_start += self.decoded.len() as u64;
        let (dlen, block) = self.read_simd_chunk(chunk_len)?;
        self.decode_simd_chunk(chunk_len, dlen, block)
    }

    /// Reads a SIMD chunk of `chunk_len` bytes to `self.buf`, and returns its decoded size and
    /// the offset of its SIMD block.
    fn read_simd_chunk(&mut self, chunk_len: usize) -> Result<(usize, usize)> {
        if !self.simd {
            return Err(Error::Corrupt.into());
        }
        self.ensure_buf(chunk_len)?;
        read_exact_or_corrupt(&mut self.r, &mut self.buf[..chunk_len])?;
        let (dlen, block) = simd_chunk_header(&self.buf[..chunk_len], self.max_block)?;
        Ok((dlen, chunk_len - block.len()))
    }

    /// Decodes the SIMD chunk that [`read_simd_chunk`](Self::read_simd_chunk) read, to
    /// `self.decoded`.
    fn decode_simd_chunk(&mut self, chunk_len: usize, dlen: usize, block: usize) -> Result<()> {
        // The decoder writes every byte, so a reused buffer needs no clearing.
        self.decoded.resize(dlen, 0);
        self.decoded_pos = 0;
        let payload = &self.buf[..chunk_len];
        let dec = if self.table_cache_bytes >= simd::MIN_CACHE_BYTES {
            let cap = self.table_cache_bytes;
            Some(
                self.simd_dec
                    .get_or_insert_with(|| Box::new(simd::Decoder::with_table_cache(cap)))
                    .as_mut(),
            )
        } else {
            None
        };
        decode_simd_chunk_with(
            dec,
            &mut self.decoded,
            payload,
            &payload[block..],
            self.ignore_crc,
        )
        .inspect_err(|_| self.decoded.clear())
    }

    fn handle_uncompressed_chunk(&mut self, chunk_len: usize) -> Result<()> {
        if chunk_len < CHECKSUM_SIZE || chunk_len > self.max_buf_size() {
            return Err(Error::Corrupt.into());
        }
        self.block_start += self.decoded.len() as u64;
        // Read the 4-byte checksum first into `buf` so we can stream the
        // payload directly into `decoded` (Go does the same).
        let n = chunk_len - CHECKSUM_SIZE;
        if n > self.max_block {
            return Err(Error::TooLarge.into());
        }
        self.ensure_buf(CHECKSUM_SIZE)?;
        read_exact_or_corrupt(&mut self.r, &mut self.buf[..CHECKSUM_SIZE])?;
        let checksum = read_u32_le(&self.buf[..CHECKSUM_SIZE]);

        // The read overwrites the n bytes; errors are sticky, so a failed read exposes nothing.
        self.decoded.resize(n, 0);
        read_uncompressed(&mut self.r, &mut self.decoded, checksum, self.ignore_crc)?;
        self.decoded_pos = 0;
        Ok(())
    }

    fn handle_eof_chunk(&mut self, chunk_len: usize) -> Result<()> {
        let want = read_eof_size(&mut self.r, chunk_len, self.ignore_stream_id)?;
        if want.is_some_and(|w| !self.stream_size().contains(&w)) {
            return Err(Error::Corrupt.into());
        }
        self.expect_eof = false;
        self.header_read = false;
        // An EOF chunk with no stream identifier since this one is an empty stream.
        let end = self.block_start + self.decoded.len() as u64;
        self.stream_start = end..=end;
        Ok(())
    }

    /// The decoded sizes of the current stream that an EOF chunk may declare: one, unless an
    /// index jump left its start a range.
    pub(super) fn stream_size(&self) -> RangeInclusive<u64> {
        let end = self.block_start + self.decoded.len() as u64;
        end - self.stream_start.end()..=end - self.stream_start.start()
    }

    fn handle_stream_identifier(&mut self, chunk_len: usize) -> Result<()> {
        let (simd, max_block) =
            read_stream_identifier(&mut self.r, chunk_len, self.max_block_user)?;
        self.simd = simd;
        self.max_block = max_block;
        self.block_start += self.decoded.len() as u64;
        self.stream_start = self.block_start..=self.block_start;
        self.decoded.clear();
        self.decoded_pos = 0;
        self.expect_eof = true;
        Ok(())
    }

    fn handle_skippable(&mut self, chunk_type: u8, chunk_len: usize) -> Result<()> {
        let id = chunk_type;
        let in_user_range = (MIN_USER_SKIPPABLE_CHUNK..=MAX_USER_NON_SKIPPABLE_CHUNK).contains(&id);
        if in_user_range {
            let cb_idx = (id - MIN_USER_SKIPPABLE_CHUNK) as usize;
            let mut maybe_cb = self.callbacks[cb_idx].take();
            if let Some(ref mut cb) = maybe_cb {
                self.cb_buf.clear();
                self.cb_buf.resize(chunk_len, 0);
                let read_res = read_exact_or_corrupt(&mut self.r, &mut self.cb_buf[..]);
                let invoke_res = read_res.and_then(|()| cb(id, &self.cb_buf));
                self.callbacks[cb_idx] = maybe_cb;
                invoke_res?;
                return Ok(());
            }
            if (MIN_USER_NON_SKIPPABLE_CHUNK..=MAX_USER_NON_SKIPPABLE_CHUNK).contains(&id) {
                return Err(Error::Corrupt.into());
            }
        }
        // Silent skip (padding 0xfe, reserved skippables 0x40..=0x7f, or
        // user-skippable without a registered callback).
        self.skip_n(chunk_len)
    }

    fn skip_n(&mut self, mut n: usize) -> Result<()> {
        let mut tmp = [0u8; 4096];
        while n > 0 {
            let take = n.min(tmp.len());
            read_exact_or_corrupt(&mut self.r, &mut tmp[..take])?;
            n -= take;
        }
        Ok(())
    }

    fn ensure_buf(&mut self, n: usize) -> Result<()> {
        let cap = self.max_buf_size();
        if n > cap {
            return Err(Error::Corrupt.into());
        }
        if self.buf.len() < n {
            self.buf.resize(n, 0);
        }
        Ok(())
    }

    fn max_buf_size(&self) -> usize {
        // MaxEncodedLen(maxBlock) + checksum.  block::max_encoded_len returns
        // None only when n > MAX_BLOCK_SIZE; capped above.
        crate::block::max_encoded_len(self.max_block).unwrap_or(MAX_BLOCK_SIZE) + CHECKSUM_SIZE
    }

    fn set_err<T>(&mut self, e: Error) -> io::Result<T> {
        self.set_io_err(e.into())
    }

    /// Store `e` as the sticky error.  Every read error must stick: a failed
    /// read may have consumed part of a chunk, so a retry would resume
    /// mid-chunk and parse garbage.  `e` itself goes to this caller so its
    /// OS code and payload survive; later calls get only kind and message.
    fn set_io_err<T>(&mut self, e: io::Error) -> io::Result<T> {
        self.err = Some(clone_io_err(&e));
        Err(e)
    }
}

// -------------------- helpers --------------------

/// Returns the decoded size and the header length of the block of a MinLZ chunk (0x02, 0x03)
/// (Go `minLZChunkLen`). The chunk type fixes the block type, so other types are corrupt, not
/// unsupported as for the block API.
pub(super) fn min_lz_chunk_len(block: &[u8]) -> Result<(usize, usize)> {
    match get_uvarint(block) {
        Some((v, n)) if v >> 24 == 0 => Ok((v as usize, n)),
        _ => Err(Error::Corrupt.into()),
    }
}

/// Returns the decoded size and the SIMD block of the payload of a SIMD chunk
/// (Go `simdChunkHeader`).
pub(crate) fn simd_chunk_header(payload: &[u8], max_block: usize) -> Result<(usize, &[u8])> {
    let Some(block) = payload.get(SIMD_HASH_SIZE..) else {
        return Err(Error::Corrupt.into());
    };
    // As for min_lz_chunk_len, other block types are corrupt.
    let (n, block) = simd::simd_header(block).map_err(|e| match e {
        BlockError::TooLarge => Error::TooLarge,
        _ => Error::Corrupt,
    })?;
    if n > max_block {
        return Err(Error::TooLarge.into());
    }
    Ok((n, block))
}

/// Decodes `block`, the SIMD block of `payload`, to `dst`, which must have the decoded size
/// (Go `decodeSIMDChunk`). Unless `ignore_hash` is set, the decoded data must match the hash
/// of `payload`.
pub(super) fn decode_simd_chunk_with(
    dec: Option<&mut simd::Decoder>,
    dst: &mut [u8],
    payload: &[u8],
    block: &[u8],
    ignore_hash: bool,
) -> Result<()> {
    let h = match dec {
        Some(d) => d.decode_hash(dst, block, !ignore_hash),
        None => simd::decode_simd_hash(dst, block, !ignore_hash),
    }
    .map_err(Error::Block)?;
    if !ignore_hash && payload[..SIMD_HASH_SIZE] != h.to_le_bytes() {
        return Err(Error::Crc.into());
    }
    Ok(())
}

enum ReadOutcome {
    Ok,
    Eof,
}

/// `read_exact` with explicit handling of zero-byte EOF when permitted.
///
/// When `allow_eof` is true and the underlying reader reports EOF *before*
/// any bytes have been read, returns `Ok(Eof)`.  Otherwise mirrors Go's
/// `readFull`: short reads and `UnexpectedEof` errors become
/// [`Error::Corrupt`].  A seek clears a sticky `UnexpectedEof` without
/// realigning to a chunk header.
fn read_full_or_eof<R: Read>(
    r: &mut R,
    buf: &mut [u8],
    allow_eof: bool,
) -> io::Result<ReadOutcome> {
    let mut total = 0;
    while total < buf.len() {
        match r.read(&mut buf[total..]) {
            Ok(0) => {
                if total == 0 && allow_eof {
                    return Ok(ReadOutcome::Eof);
                }
                let e: Error = Error::Corrupt;
                return Err(e.into());
            }
            Ok(n) => total += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Err(Error::Corrupt.into()),
            Err(e) => return Err(e),
        }
    }
    Ok(ReadOutcome::Ok)
}

/// Strip the dlen varint from a chunk body so that what remains is the raw
/// compressed bytes (used by the 0x03 chunk type's CRC).
fn strip_dlen_varint(body: &[u8]) -> Result<&[u8]> {
    let (_, n) = get_uvarint(body).ok_or(Error::Corrupt)?;
    Ok(&body[n..])
}

/// `io::Error` is not `Clone`; this duplicates the kind/message so we can
/// keep one copy as the sticky error and return another to the caller.
fn clone_io_err(e: &io::Error) -> io::Error {
    io::Error::new(e.kind(), e.to_string())
}

/// Reads the data of an uncompressed chunk to `buf` and checks it against `checksum` unless
/// `ignore_crc` (Go `readFullCRC`). It reads and checksums a piece at a time, while the piece is in
/// cache: one copy of a 4 MiB block took 1.6x as long as the pieces. Pieces are 255 KiB, not Go's
/// 32 KiB: each piece costs a read call, a syscall on an unbuffered `File` (30 KiB pieces made
/// decoding incompressible data from one 1.35x slower), and a multiple of the CRC-32C loop's 3 KiB
/// step avoids a remainder, which it runs 3x slower. A `BufReader` with more capacity than a piece
/// copies each piece through its buffer.
pub(super) fn read_uncompressed<R: Read>(
    r: &mut R,
    buf: &mut [u8],
    checksum: u32,
    ignore_crc: bool,
) -> Result<()> {
    let mut c = 0;
    for p in buf.chunks_mut(255 << 10) {
        read_exact_or_corrupt(r, p)?;
        if !ignore_crc {
            c = crc32c_update(c, p);
        }
    }
    if !ignore_crc && mask_crc32c(c) != checksum {
        return Err(Error::Crc.into());
    }
    Ok(())
}

/// Reads the body of a stream identifier chunk of chunk_len bytes, and returns whether the stream
/// holds SIMD chunks and its largest block size. It fails unless the body is the MinLZ magic with
/// bit 7 of the block size indicator clear and a block size of at most max_block_user. A longer
/// body or bit 7, which are reserved for a later version, are unsupported rather than corrupt.
pub(super) fn read_stream_identifier<R: Read>(
    r: &mut R,
    chunk_len: usize,
    max_block_user: usize,
) -> Result<(bool, usize)> {
    if chunk_len > MAGIC_BODY_LEN {
        return Err(Error::Unsupported.into());
    }
    if chunk_len != MAGIC_BODY_LEN {
        return Err(Error::Corrupt.into());
    }
    let mut tmp = [0u8; MAGIC_BODY_LEN];
    read_exact_or_corrupt(r, &mut tmp)?;
    if &tmp[..MAGIC_BODY.len()] != MAGIC_BODY {
        // Snappy/S2 fallback is out of scope.
        return Err(Error::Unsupported.into());
    }
    let indicator = tmp[MAGIC_BODY_LEN - 1];
    if indicator & STREAM_FLAG_RESERVED != 0 {
        return Err(Error::Unsupported.into());
    }
    let max_block = block_size_from_indicator(indicator).ok_or(Error::Corrupt)?;
    if max_block > max_block_user {
        return Err(Error::TooLarge.into());
    }
    Ok((indicator & STREAM_FLAG_SIMD != 0, max_block))
}

/// Reads the body of an EOF chunk of chunk_len bytes, and returns the decoded stream size it
/// declares: None for an empty body, or when ignore_stream_id skips the check. It fails unless
/// the body is one varint.
pub(super) fn read_eof_size<R: Read>(
    r: &mut R,
    chunk_len: usize,
    ignore_stream_id: bool,
) -> Result<Option<u64>> {
    if chunk_len > MAX_VARINT_LEN_64 {
        return Err(Error::Corrupt.into());
    }
    if chunk_len == 0 {
        return Ok(None);
    }
    let mut tmp = [0u8; MAX_VARINT_LEN_64];
    read_exact_or_corrupt(r, &mut tmp[..chunk_len])?;
    if ignore_stream_id {
        return Ok(None);
    }
    let (size, n) = get_uvarint(&tmp[..chunk_len]).ok_or(Error::Corrupt)?;
    if n != chunk_len {
        return Err(Error::Corrupt.into());
    }
    Ok(Some(size))
}

/// `Read::read_exact` mapped to stream errors: `UnexpectedEof` becomes
/// [`Error::Corrupt`], matching Go's `Reader.readFull`.
fn read_exact_or_corrupt<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<()> {
    match r.read_exact(buf) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Err(Error::Corrupt.into()),
        res => res,
    }
}

#[cfg(test)]
mod tests;
