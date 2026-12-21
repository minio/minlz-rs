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
use std::ops::{Deref, RangeInclusive};

use crate::Error as BlockError;
use crate::block::{self, simd};
use crate::dict::{
    self, Dict, DictBlock, DictTag, IdDisplay, SIMD_DICT_BLOCK_TYPE, SIMD_PHRASE_BLOCK_TYPE,
};

use super::crc::{crc32c_update, mask_crc32c, masked_crc32c};
use super::error::{Error, Result};
use super::format::{
    CHECKSUM_SIZE, CHUNK_HEADER_SIZE, CHUNK_TYPE_DICT, CHUNK_TYPE_DICT_ID, CHUNK_TYPE_EOF,
    CHUNK_TYPE_MINLZ_COMPRESSED_DATA, CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC,
    CHUNK_TYPE_MINLZ_SIMD, CHUNK_TYPE_REMOTE_BLOCK_REF, CHUNK_TYPE_SEARCH_INFO,
    CHUNK_TYPE_STREAM_IDENTIFIER, CHUNK_TYPE_UNCOMPRESSED_DATA, DICT_ID_SIZE, MAGIC_BODY,
    MAGIC_BODY_LEN, MAX_BLOCK_SIZE, MAX_NON_SKIPPABLE_CHUNK, MAX_STREAM_ID_LEN,
    MAX_USER_NON_SKIPPABLE_CHUNK, MAX_VARINT_LEN_64, MIN_USER_NON_SKIPPABLE_CHUNK,
    MIN_USER_SKIPPABLE_CHUNK, SIMD_HASH_SIZE, StreamId, get_uvarint, non_skippable,
    parse_stream_id, read_chunk_len, read_u32_le,
};
use super::mt_pool::Pooled;
use super::seek::Seeking;

/// Callback invoked when a user-defined chunk (`0x80..=0xfd`) is encountered.
///
/// Receives the chunk ID and a slice over the chunk's payload.  Returning an
/// error aborts decoding and surfaces as the next [`Reader::read`] error.
///
/// The slice is borrowed from the reader's internal buffer and must not be
/// retained beyond the callback invocation.
pub type UserChunkCb = Box<dyn FnMut(u8, &[u8]) -> io::Result<()> + Send>;

/// The most dictionaries from the resolver that a reader keeps.
const MAX_RESOLVED: usize = 8;

/// The function of [`ReaderBuilder::dict_resolver`].
type DictResolver = Box<dyn Fn(u64) -> io::Result<Option<Dict>> + Send + Sync>;

const USER_CB_COUNT: usize = (MAX_USER_NON_SKIPPABLE_CHUNK - MIN_USER_SKIPPABLE_CHUNK + 1) as usize;

/// Builder for [`Reader`] options.  Use the chained methods to configure, then
/// pass an [`io::Read`] to [`ReaderBuilder::build`].
#[must_use]
pub struct ReaderBuilder {
    max_block_size: usize,
    ignore_stream_id: bool,
    ignore_crc: bool,
    callbacks: [Option<UserChunkCb>; USER_CB_COUNT],
    /// A callback was registered for an id outside the user chunk range, reported by `build`.
    bad_callback_id: bool,
    dicts: Vec<Dict>,
    resolver: Option<DictResolver>,
    max_dict_size: usize,
}

impl Default for ReaderBuilder {
    fn default() -> Self {
        Self {
            max_block_size: MAX_BLOCK_SIZE,
            ignore_stream_id: false,
            ignore_crc: false,
            callbacks: std::array::from_fn(|_| None),
            bad_callback_id: false,
            dicts: Vec::new(),
            resolver: None,
            max_dict_size: dict::MAX_SIZE,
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

    /// Register a callback for chunks with ID `id`.  `id` must lie in
    /// `0x80..=0xfd`.  Only one callback per ID; later calls overwrite.
    ///
    /// The callback receives `(id, payload)` and returns an [`io::Result`].
    /// An `Err` aborts decoding and is surfaced via the next read.
    /// An `id` outside `0x80..=0xfd` makes [`build`](Self::build) fail.
    /// Non-skippable chunks (`0xc0..=0xfd`) are corrupt outside a stream, before its identifier
    /// or after its EOF chunk, also with a callback (`SPEC.md` 4.6). The first chunk of the input
    /// must be a stream identifier or an EOF chunk, unless
    /// [`ignore_stream_id`](Self::ignore_stream_id).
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

    /// Give the reader dictionaries that streams name by their ID (chunk 0x22, see
    /// [`WriterBuilder::dict_by_id`](super::WriterBuilder::dict_by_id)). Streams that embed their
    /// dictionary (chunk 0x21) don't need them. Adds to the dictionaries of earlier calls.
    /// Equivalent to Go's `ReaderDicts`.
    ///
    /// A stream that names a dictionary that the reader has neither here nor from the
    /// [resolver](Self::dict_resolver) stops at the chunk that names it with
    /// [`Error::DictMissing`], which holds the ID, in an [`io::ErrorKind::NotFound`] error. Each
    /// stream of a file stands alone: a stream that names a dictionary needs it from the
    /// application, also when an earlier stream of the file embeds it (`SPEC_DICT.md` 3.2).
    pub fn dicts(mut self, dicts: impl IntoIterator<Item = Dict>) -> Self {
        self.dicts.extend(dicts);
        self
    }

    /// Give the reader `f`, which returns the dictionary with an ID that a stream names when
    /// [`dicts`](Self::dicts) doesn't have it, or `None` if it has none, which the reader reports
    /// as [`Error::DictMissing`]. An error from `f`, or a dictionary with another ID, stops the
    /// reader. The reader keeps the last 8 dictionaries `f` returns, so streams and seeks that
    /// name one of those don't call `f` again. Equivalent to Go's `ReaderDictResolver`, which Go
    /// calls for each stream and seek.
    pub fn dict_resolver<F>(mut self, f: F) -> Self
    where
        F: Fn(u64) -> io::Result<Option<Dict>> + Send + Sync + 'static,
    {
        self.resolver = Some(Box::new(f));
        self
    }

    /// Set the size of the largest dictionary that a stream can embed (chunk 0x21), as stored in
    /// the stream, with its comment if the stream stores one. Writers store dictionaries without
    /// their comments. Larger ones give [`Error::DictTooLarge`]. The default allows the largest
    /// dictionary, about 4.4 MB. Equivalent to Go's `ReaderMaxDictSize`.
    ///
    /// The content and the phrase book of a dictionary can be stored compressed, so whatever its
    /// stored size, a dictionary that the reader keeps can take up to about 4.7 MB more memory.
    /// `0` is reported by [`build`](Self::build).
    pub fn max_dict_size(mut self, n: usize) -> Self {
        self.max_dict_size = n.min(dict::MAX_SIZE);
        self
    }

    /// Consume the builder and wrap `r` in a [`Reader`].
    ///
    /// # Errors
    /// [`io::ErrorKind::InvalidInput`] carrying an [`Error::Config`] if `max_block_size` is `0` or
    /// exceeds `MAX_BLOCK_SIZE`, `max_dict_size` is `0`, or a user chunk callback was registered
    /// for an id outside `0x80..=0xfd`.
    pub fn build<R: Read>(self, r: R) -> io::Result<Reader<R>> {
        if self.bad_callback_id {
            return Err(Error::Config("user chunk callback id must be in 0x80..=0xfd").into());
        }
        if self.max_block_size == 0 || self.max_block_size > MAX_BLOCK_SIZE {
            return Err(Error::Config("max_block_size must be in (0, MAX_BLOCK_SIZE]").into());
        }
        if self.max_dict_size == 0 {
            return Err(Error::Config("max_dict_size must be positive").into());
        }
        Ok(Reader::with_builder(r, self))
    }
}

/// Streaming reader over a MinLZ-compressed [`Read`] source.
///
/// [`Read::read`] decodes a block straight into the caller's buffer when it holds all of it,
/// which saves a copy; [`BufRead::fill_buf`] returns the block from the reader's buffer.
pub struct Reader<R> {
    pub(super) r: R,
    /// Decompressed payload of the current block, after the content of the stream's dictionary.
    pub(super) decoded: DecBuf,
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
    /// The first chunk of the input was read, or the reader started past it.
    pub(super) started: bool,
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
    /// Sticky error.  Once set, every subsequent read returns it.
    pub(super) err: Option<io::Error>,
    pub(super) callbacks: [Option<UserChunkCb>; USER_CB_COUNT],
    /// The dictionary of the current stream, if it has one.
    pub(super) dict: Option<Dict>,
    /// Set after a stream identifier with the dictionary flag, until the dictionary chunk.
    pub(super) want_dict: bool,
    /// The dictionary of the last 0x21 chunk, which later ones with the same bytes reuse, so
    /// decode buffers keep its content.
    last_dict: Option<Dict>,
    /// The application's dictionaries, see [`ReaderBuilder::dicts`].
    dicts: Vec<Dict>,
    resolver: Option<DictResolver>,
    /// The last dictionaries the resolver returned, newest last.
    resolved: Vec<Dict>,
    pub(super) max_dict_size: usize,
    /// Set after a start at an index entry that skipped the identifier of its stream, until the
    /// next identifier or EOF chunk: an identifier may then follow before any output, where the
    /// stream it starts in is found to have no EOF chunk (`SPEC.md` 4.6).
    pub(super) jumped: bool,
    /// The index of a reader that starts at its entries, and the streams it lists.
    pub(super) seeking: Option<Box<Seeking>>,
    /// Input and output buffers of decode_concurrent and append_to, kept for the next call.
    pub(super) dc_in: Vec<Vec<u8>>,
    pub(super) dc_out: Vec<DecBuf>,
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
            decoded: DecBuf::default(),
            decoded_pos: 0,
            buf: Vec::new(),
            cb_buf: Vec::new(),
            block_start: 0,
            max_block_user: b.max_block_size,
            max_block: b.max_block_size,
            header_read: b.ignore_stream_id,
            started: b.ignore_stream_id,
            simd: b.ignore_stream_id,
            expect_eof: false,
            stream_start: 0..=0,
            ignore_stream_id: b.ignore_stream_id,
            ignore_crc: b.ignore_crc,
            err: None,
            callbacks: b.callbacks,
            dict: None,
            want_dict: false,
            last_dict: None,
            dicts: b.dicts,
            resolver: b.resolver,
            resolved: Vec::new(),
            max_dict_size: b.max_dict_size,
            jumped: false,
            seeking: None,
            dc_in: Vec::new(),
            dc_out: Vec::new(),
        }
    }

    /// Reset the reader to consume from `r`, preserving options and buffers.
    pub fn reset(&mut self, r: R) {
        self.r = r;
        self.decoded.reset();
        self.dict = None;
        self.want_dict = false;
        self.last_dict = None;
        self.jumped = false;
        self.seeking = None;
        self.decoded_pos = 0;
        self.buf.clear();
        self.cb_buf.clear();
        self.block_start = 0;
        self.max_block = self.max_block_user;
        self.header_read = self.ignore_stream_id;
        self.started = self.ignore_stream_id;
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

    /// Uncompressed offset at the start of the decoded block that the reader holds, counted
    /// from the start of the first of any concatenated streams. When it holds none, as after a
    /// read that decoded a block straight into the caller's buffer, it is the offset after the
    /// blocks read, [`current_offset`](Self::current_offset).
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
                } else if chunk_type != CHUNK_TYPE_EOF
                    && (!self.started || non_skippable(chunk_type))
                {
                    return self.set_err::<()>(Error::Corrupt);
                }
                self.started = true;
            }

            let res: Result<()> = self.dict_chunk(chunk_type).and_then(|()| match chunk_type {
                CHUNK_TYPE_MINLZ_COMPRESSED_DATA | CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC => {
                    self.skip_compressed_or_decode(chunk_type, chunk_len, &mut n)
                }
                CHUNK_TYPE_MINLZ_SIMD => self.skip_simd_or_decode(chunk_len, &mut n),
                CHUNK_TYPE_UNCOMPRESSED_DATA => self.skip_uncompressed_or_decode(chunk_len, &mut n),
                // A concatenated stream may follow; the next header read
                // reports UnexpectedEof if none does.
                CHUNK_TYPE_EOF => self.handle_eof_chunk(chunk_len),
                CHUNK_TYPE_STREAM_IDENTIFIER => self.handle_stream_identifier(chunk_len),
                CHUNK_TYPE_DICT | CHUNK_TYPE_DICT_ID => self.read_dict(chunk_type, chunk_len),
                t if t <= MAX_NON_SKIPPABLE_CHUNK => Err(Error::Unsupported.into()),
                _ => self.handle_skippable(chunk_type, chunk_len),
            });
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
        let (dlen, typ, hdr) = self.check_compressed(chunk_len)?;
        if (dlen as u64) > *n {
            // Need decode for the partial block.
            self.pass_block();
            self.decode_compressed(chunk_type, chunk_len, dlen, typ, hdr, &mut [])?;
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
        let (dlen, typ, block) = self.read_simd_chunk(chunk_len)?;
        self.pass_block();
        if (dlen as u64) > *n {
            self.decode_simd_chunk(chunk_len, dlen, typ, block, &mut [])?;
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
            self.pass_block();
            self.ensure_buf(CHECKSUM_SIZE)?;
            read_exact_or_corrupt(&mut self.r, &mut self.buf[..CHECKSUM_SIZE])?;
            let checksum = read_u32_le(&self.buf[..CHECKSUM_SIZE]);
            self.decoded.room(n2, self.dict.as_ref(), self.max_block);
            let dst = self.decoded.out_mut(n2);
            read_uncompressed(&mut self.r, dst, checksum, self.ignore_crc)?;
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
    /// (one worker); use [`Read::read`] for the lowest-overhead single-threaded path, and on
    /// targets without threads, such as wasm32-wasip1, which can't spawn them.
    ///
    /// The buffers of each thread are sized for the largest block the reader
    /// accepts, [`ReaderBuilder::max_block_size`] until it has read a stream
    /// identifier. Setting that to the stream's block size uses less memory
    /// with small blocks. The reader keeps up to 64 MiB of them for its next
    /// call, as [`append_to`](Self::append_to) does.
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
        // A failed read can leave the block that failed in the buffer: the error comes first.
        if let Some(err) = &self.err {
            return Err(clone_io_err(err));
        }
        if self.decoded_pos < self.decoded.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "decode_concurrent called after Read",
            ));
        }
        // The blocks that the decode passes on count in block_start, as Go's do, so the reader
        // ends at the end of the output, also for a seek from there.
        self.block_start += self.decoded.len() as u64;
        self.decoded.clear();
        self.decoded_pos = 0;
        super::mt_reader::decode_concurrent_into(self, w, threads).or_else(|e| self.set_io_err(e))
    }
}

impl<R: Read> Reader<R> {
    /// Decodes the rest of the stream and appends it to `dst`, on up to `threads` threads, `0`
    /// for the host's available parallelism. Equivalent to Go's `AppendTo`.
    ///
    /// The blocks decode concurrently straight into `dst`, and the data of uncompressed chunks is
    /// read into it. `dst` grows as needed; when it has room for the whole output, no output is
    /// copied. [`append_decompressed`](super::append_decompressed) decodes a stream in memory.
    ///
    /// Returns [`io::ErrorKind::InvalidInput`] while the reader holds decoded bytes that
    /// [`Read::read`] hasn't returned. Like [`decode_concurrent`](Self::decode_concurrent), it
    /// keeps up to 64 MiB of buffers for the next call, and decodes on spawned threads, also with
    /// `threads == 1`, which targets without threads, such as wasm32-wasip1, can't spawn: there
    /// use [`append_decompressed`](super::append_decompressed) with one thread, or
    /// [`Read::read`].
    ///
    /// # Errors
    /// The errors of reading the stream, and [`Error::TooLarge`] if the output would be larger
    /// than `max` bytes. On an error, `dst` holds every block before the one that failed. Errors
    /// are sticky: later reads return them too.
    pub fn append_to(
        &mut self,
        dst: &mut Vec<u8>,
        max: Option<usize>,
        threads: usize,
    ) -> io::Result<()> {
        let threads = super::worker_count(threads);
        // A failed read can leave the block that failed in the buffer: the error comes first.
        if let Some(err) = &self.err {
            return Err(clone_io_err(err));
        }
        if self.decoded_pos < self.decoded.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "append_to called after Read",
            ));
        }
        self.pass_block();
        super::append::append_to(self, dst, max, threads).or_else(|e| self.set_io_err(e))
    }
}

impl<R: Read> Reader<R> {
    /// Reads chunks until `self.decoded` has unread bytes, a block went straight into `p`, which
    /// holds all of it, or the stream has ended gracefully. Returns the bytes in `p`.
    fn fill_decoded(&mut self, p: &mut [u8]) -> io::Result<usize> {
        loop {
            if self.decoded_pos < self.decoded.len() {
                return Ok(0);
            }
            let mut hdr = [0u8; CHUNK_HEADER_SIZE];
            match read_full_or_eof(&mut self.r, &mut hdr, !self.expect_eof) {
                Ok(ReadOutcome::Eof) => return Ok(0),
                Ok(ReadOutcome::Ok) => {}
                Err(e) => return self.set_io_err(e),
            }
            let chunk_type = hdr[0];
            let chunk_len = read_chunk_len(&hdr[1..]);

            if !self.header_read {
                if chunk_type == CHUNK_TYPE_STREAM_IDENTIFIER {
                    self.header_read = true;
                } else if chunk_type != CHUNK_TYPE_EOF
                    && (!self.started || non_skippable(chunk_type))
                {
                    return self.set_err(Error::Corrupt);
                }
                self.started = true;
            }

            let res: Result<usize> = self.dict_chunk(chunk_type).and_then(|()| match chunk_type {
                CHUNK_TYPE_MINLZ_COMPRESSED_DATA | CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC => {
                    self.handle_compressed_chunk(chunk_type, chunk_len, p)
                }
                CHUNK_TYPE_MINLZ_SIMD => self.handle_simd_chunk(chunk_len, p),
                CHUNK_TYPE_UNCOMPRESSED_DATA => self.handle_uncompressed_chunk(chunk_len, p),
                CHUNK_TYPE_EOF => self.handle_eof_chunk(chunk_len).map(|()| 0),
                CHUNK_TYPE_STREAM_IDENTIFIER => {
                    self.handle_stream_identifier(chunk_len).map(|()| 0)
                }
                CHUNK_TYPE_DICT | CHUNK_TYPE_DICT_ID => {
                    self.read_dict(chunk_type, chunk_len).map(|()| 0)
                }
                t if t <= MAX_NON_SKIPPABLE_CHUNK => Err(Error::Unsupported.into()),
                _ => self.handle_skippable(chunk_type, chunk_len).map(|()| 0),
            });
            match res {
                Ok(0) => {}
                Ok(n) => return Ok(n),
                Err(e) => return self.set_io_err(e),
            }
            // Else loop: either decoded was populated (top-of-loop returns
            // Ok(0)) or this was a metadata chunk and we read another.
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
        let n = self.fill_decoded(p)?;
        if n > 0 {
            return Ok(n);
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
        self.fill_decoded(&mut [])?;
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
    /// Reads and decodes a MinLZ chunk, straight into `p` if it holds the block, and returns the
    /// bytes in `p`.
    fn handle_compressed_chunk(
        &mut self,
        chunk_type: u8,
        chunk_len: usize,
        p: &mut [u8],
    ) -> Result<usize> {
        if chunk_len < CHECKSUM_SIZE {
            return Err(Error::Corrupt.into());
        }
        self.pass_block();
        self.ensure_buf(chunk_len)?;
        read_exact_or_corrupt(&mut self.r, &mut self.buf[..chunk_len])?;
        let (dlen, typ, hdr) = self.check_compressed(chunk_len)?;
        self.decode_compressed(chunk_type, chunk_len, dlen, typ, hdr, p)
    }

    /// Checks the header of the block of the MinLZ chunk (0x02, 0x03) of `chunk_len` bytes in
    /// `self.buf`, and returns its decoded size, type and header length.
    fn check_compressed(&self, chunk_len: usize) -> Result<(usize, u8, usize)> {
        // Body wire format is `[varint(dlen | type << 24), compressed]` — the leading
        // `0` marker is only present in the standalone block format.
        let body = &self.buf[CHECKSUM_SIZE..chunk_len];
        let (dlen, hdr, typ) = minlz_chunk_header(body)?;
        if dlen > self.max_block {
            return Err(Error::TooLarge.into());
        }
        block_dict(self.dict.as_ref(), typ, dlen, self.max_block)?;
        if dlen == 0 || dlen < body.len() - hdr {
            return Err(Error::Corrupt.into());
        }
        Ok((dlen, typ, hdr))
    }

    /// Decodes the block that [`check_compressed`](Self::check_compressed) checked to `p` if it
    /// holds it, with the content of a dictionary in place, else to `self.decoded`, after the
    /// content (Go `blockDst`). Returns the bytes in `p`.
    fn decode_compressed(
        &mut self,
        chunk_type: u8,
        chunk_len: usize,
        dlen: usize,
        typ: u8,
        hdr: usize,
        p: &mut [u8],
    ) -> Result<usize> {
        let checksum = read_u32_le(&self.buf[..CHECKSUM_SIZE]);
        let body = &self.buf[CHECKSUM_SIZE..chunk_len];
        let d = self.dict.as_ref();
        let direct = holds(p, dlen);
        let out: &[u8] = if direct {
            decode_minlz_block_to(&mut p[..dlen], body, typ, hdr, d)?;
            &p[..dlen]
        } else {
            self.decoded.room(dlen, d, self.max_block);
            decode_minlz_block(&mut self.decoded, body, dlen, typ, hdr, d)?;
            &self.decoded
        };
        debug_assert_eq!(out.len(), dlen);
        if !self.ignore_crc {
            check_minlz_crc(chunk_type, checksum, &body[hdr..], out)?;
        }
        Ok(self.block_done(dlen, direct))
    }

    /// Records a block of `n` bytes that went to `p` if `direct`, else to `self.decoded`, and
    /// returns the bytes in `p` (Go `blockDone`). A block in `p` is passed on whole:
    /// `self.decoded` doesn't hold it, so it counts in `block_start`, and a seek into it goes
    /// through the index.
    fn block_done(&mut self, n: usize, direct: bool) -> usize {
        if !direct {
            return 0;
        }
        self.block_start += n as u64;
        n
    }

    /// Counts the decoded block in `block_start` and drops it, before the next one: a failed
    /// decode of that leaves the reader at its start, with nothing decoded.
    fn pass_block(&mut self) {
        self.block_start += self.decoded.len() as u64;
        self.decoded.clear();
        self.decoded_pos = 0;
    }

    /// Reads and decodes a SIMD chunk, as
    /// [`handle_compressed_chunk`](Self::handle_compressed_chunk).
    fn handle_simd_chunk(&mut self, chunk_len: usize, p: &mut [u8]) -> Result<usize> {
        self.pass_block();
        let (dlen, typ, block) = self.read_simd_chunk(chunk_len)?;
        self.decode_simd_chunk(chunk_len, dlen, typ, block, p)
    }

    /// Reads a SIMD chunk of `chunk_len` bytes to `self.buf`, and returns its decoded size, block
    /// type and the offset of its SIMD block.
    fn read_simd_chunk(&mut self, chunk_len: usize) -> Result<(usize, u8, usize)> {
        if !self.simd {
            return Err(Error::Corrupt.into());
        }
        self.ensure_buf(chunk_len)?;
        read_exact_or_corrupt(&mut self.r, &mut self.buf[..chunk_len])?;
        let (dlen, typ, block) = simd_chunk_block(&self.buf[..chunk_len], self.max_block)?;
        block_dict(self.dict.as_ref(), typ, dlen, self.max_block)?;
        Ok((dlen, typ, chunk_len - block.len()))
    }

    /// Decodes the SIMD chunk that [`read_simd_chunk`](Self::read_simd_chunk) read, to `p` if
    /// it holds the block and the block uses no dictionary, else to `self.decoded`, after the
    /// content of the stream's dictionary. Returns the bytes in `p`.
    fn decode_simd_chunk(
        &mut self,
        chunk_len: usize,
        dlen: usize,
        typ: u8,
        block: usize,
        p: &mut [u8],
    ) -> Result<usize> {
        let payload = &self.buf[..chunk_len];
        let d = block_dict(self.dict.as_ref(), typ, dlen, self.max_block)?;
        // With the content in place, blocks that use the dictionary decode slower (Go `blockDst`).
        let direct = d.is_none() && holds(p, dlen);
        // The decoder writes every byte, so a reused buffer needs no clearing.
        let dst = if direct {
            &mut p[..dlen]
        } else {
            self.decoded.room(dlen, self.dict.as_ref(), self.max_block);
            match d {
                Some(_) => self.decoded.with_content_mut(dlen),
                None => self.decoded.out_mut(dlen),
            }
        };
        decode_simd_chunk(dst, payload, &payload[block..], d, typ, self.ignore_crc)
            .inspect_err(|_| self.decoded.clear())?;
        Ok(self.block_done(dlen, direct))
    }

    /// Reads an uncompressed chunk, straight into `p` if it holds the data, and returns the bytes
    /// in `p`.
    fn handle_uncompressed_chunk(&mut self, chunk_len: usize, p: &mut [u8]) -> Result<usize> {
        if chunk_len < CHECKSUM_SIZE || chunk_len > self.max_buf_size() {
            return Err(Error::Corrupt.into());
        }
        self.pass_block();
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
        let direct = holds(p, n);
        let dst = if direct {
            &mut p[..n]
        } else {
            self.decoded.room(n, self.dict.as_ref(), self.max_block);
            self.decoded.out_mut(n)
        };
        read_uncompressed(&mut self.r, dst, checksum, self.ignore_crc)?;
        Ok(self.block_done(n, direct))
    }

    pub(super) fn handle_eof_chunk(&mut self, chunk_len: usize) -> Result<()> {
        let want = read_eof_size(&mut self.r, chunk_len, self.ignore_stream_id)?;
        if want.is_some_and(|w| !self.stream_size().contains(&w)) {
            return Err(Error::Corrupt.into());
        }
        self.expect_eof = false;
        self.header_read = false;
        self.jumped = false;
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

    pub(super) fn handle_stream_identifier(&mut self, chunk_len: usize) -> Result<()> {
        let since_jump = self.block_start + self.decoded.len() as u64 > *self.stream_start.end();
        self.begin_stream(chunk_len, since_jump)?;
        self.block_start += self.decoded.len() as u64;
        self.stream_start = self.block_start..=self.block_start;
        self.decoded.clear();
        self.decoded_pos = 0;
        Ok(())
    }

    /// Reads the body of a stream identifier chunk of `chunk_len` bytes, which starts a stream
    /// (Go `readStreamID`). `since_jump` reports output since a start at an index entry that
    /// skipped an identifier.
    pub(super) fn begin_stream(&mut self, chunk_len: usize, since_jump: bool) -> Result<()> {
        // A MinLZ stream ends with its EOF chunk before the next stream, as before the end of the
        // input (SPEC.md 4.6). A start that skipped the identifier of its stream may be at the
        // next identifier, before any output of the stream.
        if self.expect_eof && (!self.jumped || since_jump) {
            return Err(Error::Corrupt.into());
        }
        let mut tmp = [0u8; MAX_STREAM_ID_LEN];
        let body = read_stream_identifier_body(&mut self.r, chunk_len, &mut tmp)?;
        let id = parse_minlz_stream_id(body, self.max_block_user)?;
        (self.simd, self.max_block) = (id.simd, id.max_block);
        (self.dict, self.want_dict) = (None, id.dict);
        (self.expect_eof, self.jumped) = (true, false);
        Ok(())
    }

    pub(super) fn handle_skippable(&mut self, chunk_type: u8, chunk_len: usize) -> Result<()> {
        if chunk_type == CHUNK_TYPE_REMOTE_BLOCK_REF && self.want_dict {
            return self.dict_ref(chunk_len);
        }
        let id = chunk_type;
        let in_user_range = (MIN_USER_SKIPPABLE_CHUNK..=MAX_USER_NON_SKIPPABLE_CHUNK).contains(&id);
        if in_user_range {
            let cb_idx = (id - MIN_USER_SKIPPABLE_CHUNK) as usize;
            let mut maybe_cb = self.callbacks[cb_idx].take();
            if let Some(ref mut cb) = maybe_cb {
                self.cb_buf.clear();
                self.cb_buf.resize(chunk_len, 0);
                let read_res = read_exact_or_corrupt(&mut self.r, &mut self.cb_buf[..]);
                let invoke_res = read_res.and_then(|()| cb(id, &self.cb_buf).map_err(app_err));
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

    pub(super) fn skip_n(&mut self, mut n: usize) -> Result<()> {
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

    pub(super) fn max_buf_size(&self) -> usize {
        // MaxEncodedLen(maxBlock) + checksum.  block::max_encoded_len returns
        // None only when n > MAX_BLOCK_SIZE; capped above.
        crate::block::max_encoded_len(self.max_block).unwrap_or(MAX_BLOCK_SIZE) + CHECKSUM_SIZE
    }

    /// Checks that chunks of type `t` are dictionary chunks exactly where one must be: directly
    /// after a stream identifier with the dictionary flag (`SPEC_DICT.md` 3.2, Go `dictChunk`).
    /// A sidecar has a 0x47 chunk there instead, which references the dictionary chunk, and
    /// which only 0x44 chunks may come before (3.5, A.3). A sidecar holds no blocks: from the
    /// first of these chunks to the EOF chunk, the stream is read as between streams, where
    /// blocks are corrupt. So no block decodes without its dictionary.
    pub(super) fn dict_chunk(&mut self, t: u8) -> Result<()> {
        if self.want_dict && (t == CHUNK_TYPE_SEARCH_INFO || t == CHUNK_TYPE_REMOTE_BLOCK_REF) {
            self.header_read = false;
            return Ok(());
        }
        if (t == CHUNK_TYPE_DICT || t == CHUNK_TYPE_DICT_ID) != self.want_dict {
            return Err(Error::Corrupt.into());
        }
        Ok(())
    }

    /// Reads the 0x47 chunk of `n` bytes that a sidecar has where a dictionary chunk must be
    /// (Go `dictRef`). It must start with the reference to the dictionary chunk: two varints, the
    /// second the maximum block size (`SPEC_DICT.md` 3.5). Decoders check no more of it (A.3).
    pub(super) fn dict_ref(&mut self, n: usize) -> Result<()> {
        self.want_dict = false;
        let mut b = [0; 2 * MAX_VARINT_LEN_64];
        let k = n.min(b.len());
        read_exact_or_corrupt(&mut self.r, &mut b[..k])?;
        let size = get_uvarint(&b[..k]).and_then(|(_, i)| get_uvarint(&b[i..k]));
        if size.is_none_or(|(v, _)| v != self.max_block as u64) {
            return Err(Error::Corrupt.into());
        }
        self.skip_n(n - k)
    }

    /// Reads a dictionary chunk of type `t` and `n` bytes, whose dictionary is that of the stream
    /// (Go `readDict`).
    pub(super) fn read_dict(&mut self, t: u8, n: usize) -> Result<()> {
        self.want_dict = false;
        let d = if t == CHUNK_TYPE_DICT {
            self.embedded_dict(n)?
        } else {
            if n != DICT_ID_SIZE {
                return Err(Error::Corrupt.into());
            }
            let mut id = [0; DICT_ID_SIZE];
            read_exact_or_corrupt(&mut self.r, &mut id)?;
            self.app_dict(u64::from_le_bytes(id))?
        };
        self.dict = Some(d);
        Ok(())
    }

    /// Reads the dictionary of a 0x21 chunk of `n` bytes, checked as `SPEC_DICT.md` A.1 says.
    /// One that the reader has with the same bytes stands in for it, so decode buffers that hold
    /// its content keep it.
    fn embedded_dict(&mut self, n: usize) -> Result<Dict> {
        if !(DICT_ID_SIZE + 2..=dict::MAX_SIZE).contains(&n) {
            return Err(Error::Corrupt.into());
        }
        if n > self.max_dict_size {
            return Err(Error::DictTooLarge.into());
        }
        let mut b = vec![0; n];
        read_exact_or_corrupt(&mut self.r, &mut b)?;
        self.dict_of(&b)
    }

    /// Returns the dictionary stored as `b`, the data of a 0x21 chunk (Go `dictOf`): one the
    /// reader has with the same bytes, with or without its comment, or else `b` parsed, which it
    /// keeps.
    pub(super) fn dict_of(&mut self, b: &[u8]) -> Result<Dict> {
        let stored_as = |d: &&Dict| {
            d.id().to_le_bytes() == b[..DICT_ID_SIZE] && (d.bare() == b || d.as_bytes() == b)
        };
        let seek_dicts = self
            .seeking
            .iter()
            .flat_map(|s| s.dicts.iter().map(|(_, d)| d));
        let have = self.last_dict.iter().chain(seek_dicts).chain(&self.dicts);
        let d = match have.into_iter().find(stored_as) {
            Some(d) => d.clone(),
            None => Dict::parse(b).map_err(Error::Block)?,
        };
        self.last_dict = Some(d.clone());
        Ok(d)
    }

    /// Returns the application's dictionary with ID `id`, from [`ReaderBuilder::dicts`] or else
    /// the resolver, which joins them, or [`Error::DictMissing`]. A 0x22 chunk resolves to no other
    /// dictionary, as streams are independent (`SPEC_DICT.md` 3.2).
    pub(super) fn app_dict(&mut self, id: u64) -> Result<Dict> {
        if let Some(d) = self
            .dicts
            .iter()
            .chain(&self.resolved)
            .find(|d| d.id() == id)
        {
            return Ok(d.clone());
        }
        let res = self.resolver.as_ref().map(|f| f(id).map_err(app_err));
        match res.transpose()?.flatten() {
            Some(d) if d.id() == id => {
                // A resolver can read and parse a file for each call, and streams of one file
                // often name the same dictionary. Bounded, as a file can name many.
                if self.resolved.len() == MAX_RESOLVED {
                    self.resolved.remove(0);
                }
                self.resolved.push(d.clone());
                Ok(d)
            }
            Some(d) => Err(io::Error::other(format!(
                "minlz: dictionary resolver gave dictionary {} for {}",
                IdDisplay(d.id()),
                IdDisplay(id)
            ))),
            None => Err(Error::DictMissing(id).into()),
        }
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

/// Returns the decoded size, the header length and the type of the block of a MinLZ chunk (0x02,
/// 0x03) (Go `minLZChunkHeader`). The chunk type fixes the block type to 0, 3 or 5, so other
/// types are corrupt, not unsupported as for the block API.
pub(super) fn minlz_chunk_header(block: &[u8]) -> Result<(usize, usize, u8)> {
    match get_uvarint(block) {
        Some((v, n)) if matches!(v >> 24, 0 | 3 | 5) => {
            Ok(((v & ((1 << 24) - 1)) as usize, n, (v >> 24) as u8))
        }
        _ => Err(Error::Corrupt.into()),
    }
}

/// Returns the dictionary of a block of type `typ` and `n` bytes in a stream with dictionary
/// `d`, or none (Go `blockDictOf`): for types 2-5 `d`, else `None`. The stream must have one,
/// with a phrase book for types 4 and 5, whose content and the block fit `max_block`, the
/// maximum block size (`SPEC_DICT.md` 3.3).
pub(super) fn block_dict(
    d: Option<&Dict>,
    typ: u8,
    n: usize,
    max_block: usize,
) -> Result<Option<&Dict>> {
    if typ < SIMD_DICT_BLOCK_TYPE {
        return Ok(None);
    }
    match d {
        Some(d) if typ < SIMD_PHRASE_BLOCK_TYPE || d.phrases().is_some() => {
            if d.content_size() + n > max_block {
                return Err(Error::TooLarge.into());
            }
            Ok(Some(d))
        }
        _ => Err(Error::Corrupt.into()),
    }
}

/// Decodes the block of a MinLZ chunk, `body` with its header of `hdr` bytes, of type `typ` and
/// `dlen` bytes, as the output of `dst`. Blocks of types 3 and 5 use `d`, the stream's
/// dictionary, whose content `dst` starts with.
pub(super) fn decode_minlz_block(
    dst: &mut DecBuf,
    body: &[u8],
    dlen: usize,
    typ: u8,
    hdr: usize,
    d: Option<&Dict>,
) -> Result<()> {
    dst.end = dst.start;
    let n = match d.filter(|_| typ != 0) {
        None => block::decode_chunk_body_into(&mut dst.buf, dst.start, body),
        Some(d) => {
            let blk = DictBlock {
                typ,
                size: dlen,
                header: body,
                body: &body[hdr..],
            };
            block::decode_dict_into(&mut dst.buf, dst.start, d, &blk).map(|()| dlen)
        }
    }
    .map_err(Error::Block)?;
    dst.end = dst.start + n;
    Ok(())
}

/// [`decode_minlz_block`] to `dst`, which has the decoded size. Blocks of types 3 and 5 use `d`
/// with its content in place.
pub(super) fn decode_minlz_block_to(
    dst: &mut [u8],
    body: &[u8],
    typ: u8,
    hdr: usize,
    d: Option<&Dict>,
) -> Result<()> {
    match d.filter(|_| typ != 0) {
        None => block::decode_chunk_body_to(dst, body),
        Some(d) => {
            let blk = DictBlock {
                typ,
                size: dst.len(),
                header: body,
                body: &body[hdr..],
            };
            block::decode_dict_to(dst, d, &blk)
        }
    }
    .map_err(|e| Error::Block(e).into())
}

/// Checks `checksum`, the CRC of a MinLZ chunk of type `chunk_type`: over `block`, the block
/// after its header, for 0x03, else over `out`, its output.
pub(super) fn check_minlz_crc(
    chunk_type: u8,
    checksum: u32,
    block: &[u8],
    out: &[u8],
) -> Result<()> {
    let c = if chunk_type == CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC {
        block
    } else {
        out
    };
    if masked_crc32c(c) != checksum {
        return Err(Error::Crc.into());
    }
    Ok(())
}

/// Reports whether `p` holds a block of `n` bytes, which then decodes straight into it, saving the
/// copy from the reader's buffer.
fn holds(p: &[u8], n: usize) -> bool {
    n > 0 && p.len() >= n
}

/// Returns the decoded size, the type and the SIMD block of the payload of a SIMD chunk
/// (Go `simdChunkBlock`). As for [`minlz_chunk_header`], types other than 1, 2 and 4 are corrupt.
pub(super) fn simd_chunk_block(payload: &[u8], max_block: usize) -> Result<(usize, u8, &[u8])> {
    let Some(block) = payload.get(SIMD_HASH_SIZE..) else {
        return Err(Error::Corrupt.into());
    };
    let (n, typ, block) = simd::simd_header_of(block, true).map_err(|e| match e {
        BlockError::TooLarge => Error::TooLarge,
        _ => Error::Corrupt,
    })?;
    if n > max_block {
        return Err(Error::TooLarge.into());
    }
    Ok((n, typ, block))
}

/// Decodes `block`, the SIMD block of `payload`, to `dst`, which must have the decoded size
/// (Go `decodeSIMDChunkDict`). Unless `ignore_hash` is set, the decoded data must match the hash
/// of `payload`. A block of type 2 or 4 uses `d`, the stream's dictionary: then `dst` starts with
/// the content of `d`, and the hash is of the output after it.
pub(super) fn decode_simd_chunk(
    dst: &mut [u8],
    payload: &[u8],
    block: &[u8],
    d: Option<&Dict>,
    typ: u8,
    ignore_hash: bool,
) -> Result<()> {
    let h = match d {
        None => simd::decode_simd_hash(dst, block, !ignore_hash),
        Some(d) => {
            let phrases = typ == SIMD_PHRASE_BLOCK_TYPE;
            simd::decode_simd_dict(dst, block, d, phrases, false, !ignore_hash)
        }
    }
    .map_err(Error::Block)?;
    if !ignore_hash && payload[..SIMD_HASH_SIZE] != h.to_le_bytes() {
        return Err(Error::Crc.into());
    }
    Ok(())
}

pub(super) enum ReadOutcome {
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
pub(super) fn read_full_or_eof<R: Read>(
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

/// Returns `e`, the error of a resolver, a chunk callback or a seek back that stops the reader,
/// with another kind if it is `Interrupted`, as Go passes on a resolver's `io.EOF` as
/// `io.ErrUnexpectedEOF`: the reader keeps the error for later calls, and callers such as
/// `read_to_end` retry `Interrupted` forever.
pub(super) fn app_err(e: io::Error) -> io::Error {
    match e.kind() {
        io::ErrorKind::Interrupted => io::Error::other(e),
        _ => e,
    }
}

/// `io::Error` is not `Clone`; this duplicates the kind/message so we can
/// keep one copy as the sticky error and return another to the caller.
pub(super) fn clone_io_err(e: &io::Error) -> io::Error {
    // A stream error stays one, so callers can still tell which, such as a missing dictionary.
    match e.get_ref().and_then(|i| i.downcast_ref::<Error>()) {
        Some(se) => io::Error::new(e.kind(), se.clone()),
        None => io::Error::new(e.kind(), e.to_string()),
    }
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

/// Reads the body of a stream identifier chunk of chunk_len bytes to `tmp`, and returns it. A
/// longer body than this version reads comes from a later version, so it is unsupported rather
/// than corrupt.
fn read_stream_identifier_body<'a, R: Read>(
    r: &mut R,
    chunk_len: usize,
    tmp: &'a mut [u8; MAX_STREAM_ID_LEN],
) -> Result<&'a [u8]> {
    if chunk_len > MAX_STREAM_ID_LEN {
        return Err(Error::Unsupported.into());
    }
    if chunk_len < MAGIC_BODY_LEN {
        return Err(Error::Corrupt.into());
    }
    let body = &mut tmp[..chunk_len];
    read_exact_or_corrupt(r, body)?;
    Ok(body)
}

/// Returns the identifier of the stream identifier body `body`. It fails unless the body is the
/// MinLZ magic with a valid stream info byte and extension bytes (`SPEC.md` 4.1) and a block size
/// of at most max_block_user. Flags this version doesn't know come from a later version, so they
/// are unsupported rather than corrupt.
fn parse_minlz_stream_id(body: &[u8], max_block_user: usize) -> Result<StreamId> {
    if &body[..MAGIC_BODY.len()] != MAGIC_BODY {
        // Snappy/S2 fallback is out of scope.
        return Err(Error::Unsupported.into());
    }
    let id = parse_stream_id(body)?;
    if id.max_block > max_block_user {
        return Err(Error::TooLarge.into());
    }
    Ok(id)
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
pub(super) fn read_exact_or_corrupt<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<()> {
    match r.read_exact(buf) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Err(Error::Corrupt.into()),
        res => res,
    }
}

/// The buffer that a reader decodes blocks to (Go `decBuf`). In a stream with a dictionary it
/// starts with the content, which blocks decode after (`SPEC_DICT.md` Appendix B), so the content
/// is copied once per buffer and dictionary. Derefs to the output of the last block.
#[derive(Default)]
pub(super) struct DecBuf {
    /// The content, the output, then bytes of earlier outputs. Its length only grows, so blocks
    /// overwrite those bytes, and the zero-fill of decoders that write every byte is only where
    /// it grows.
    buf: Vec<u8>,
    /// Where the output starts in `buf`: after the content of the dictionary of `tag`, or at 0.
    start: usize,
    /// Where the output ends in `buf`.
    end: usize,
    /// The dictionary whose content `buf` starts with, if any.
    tag: Option<DictTag>,
}

impl DecBuf {
    /// Prepares the buffer for a block of `n` bytes in a stream with dictionary `sd`, which one of
    /// the methods below then writes (Go `decBuf.room`). The block follows the content of `sd` when both fit in
    /// `limit`, the maximum block size, or in the buffer, as blocks of types 2-5 always do. Others,
    /// of types 0 and 1, start at 0, which drops the content: it is copied back for the next
    /// block that fits after it (`SPEC_DICT.md` 3.3).
    pub(super) fn room(&mut self, n: usize, sd: Option<&Dict>, limit: usize) {
        let cl = sd.map_or(0, Dict::content_size);
        match sd {
            Some(d) if cl > 0 && cl + n <= limit.max(self.buf.capacity()) => {
                if !self.tag.as_ref().is_some_and(|t| d.is(t)) {
                    let (c, k) = (d.content().bytes(), cl.min(self.buf.len()));
                    self.buf[..k].copy_from_slice(&c[..k]);
                    self.buf.extend_from_slice(&c[k..]);
                    self.tag = Some(d.tag());
                }
                self.start = cl;
            }
            _ => {
                self.tag = None;
                self.start = 0;
            }
        }
        self.end = self.start;
    }

    /// The output of a block of `n` bytes. It holds bytes of earlier blocks, for decoders that
    /// write every byte.
    pub(super) fn out_mut(&mut self, n: usize) -> &mut [u8] {
        self.grow(n);
        &mut self.buf[self.start..self.end]
    }

    /// The content, then the output of a block of `n` bytes, as [`out_mut`](Self::out_mut).
    pub(super) fn with_content_mut(&mut self, n: usize) -> &mut [u8] {
        self.grow(n);
        &mut self.buf[..self.end]
    }

    /// Makes the output `n` bytes, zero-filled where the buffer grows.
    fn grow(&mut self, n: usize) {
        self.end = self.start + n;
        if self.buf.len() < self.end {
            self.buf.resize(self.end, 0);
        }
    }

    /// Drops the output.
    pub(super) fn clear(&mut self) {
        self.end = self.start;
    }

    /// Drops the output and the content, and keeps the memory.
    pub(super) fn reset(&mut self) {
        (self.start, self.end, self.tag) = (0, 0, None);
    }
}

impl Deref for DecBuf {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.buf[self.start..self.end]
    }
}

impl Pooled for DecBuf {
    fn with_capacity(n: usize) -> Self {
        DecBuf {
            buf: Vec::with_capacity(n),
            ..DecBuf::default()
        }
    }

    fn capacity(&self) -> usize {
        self.buf.capacity()
    }
}

#[cfg(test)]
mod tests;
