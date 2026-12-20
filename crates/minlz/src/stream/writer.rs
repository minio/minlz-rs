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

//! Streaming writer (single-threaded).
//!
//! Index generation and appending are handled here via
//! [`WriterBuilder::generate_index`] / [`WriterBuilder::append_index`]
//! and [`Writer::close_index`].  For the multi-threaded variant see
//! [`super::MtWriter`].

use std::io::{self, Write};

use crate::block::{self, ChunkBlock, EncodeOptions};
use crate::dict::Dict;
use crate::index::{Index, StreamInfo};
use crate::xxh3;

use super::crc::masked_crc32c;
use super::error::Error;
use super::format::{
    CHECKSUM_SIZE, CHUNK_HEADER_SIZE, CHUNK_TYPE_DICT, CHUNK_TYPE_DICT_ID, CHUNK_TYPE_EOF,
    CHUNK_TYPE_MINLZ_COMPRESSED_DATA, CHUNK_TYPE_MINLZ_SIMD, CHUNK_TYPE_PADDING,
    CHUNK_TYPE_UNCOMPRESSED_DATA, DEFAULT_BLOCK_SIZE, DICT_ID_SIZE, MAGIC_BODY, MAX_BLOCK_SIZE,
    MAX_USER_CHUNK_SIZE, MAX_USER_NON_SKIPPABLE_CHUNK, MAX_VARINT_LEN_64, MIN_BLOCK_SIZE,
    MIN_USER_SKIPPABLE_CHUNK, SIMD_HASH_SIZE, make_dict_stream_header, make_stream_header,
    put_uvarint,
};

/// Byte counts reported by [`Writer::written`] and [`MtWriter::written`](super::MtWriter::written).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Written {
    /// Uncompressed bytes encoded into blocks; input still buffered is not counted.
    pub uncompressed: u64,
    /// Compressed bytes written to the sink.
    pub compressed: u64,
}

/// Builder for [`Writer`] options.
#[must_use]
pub struct WriterBuilder {
    block_size: usize,
    level: block::Level,
    uncompressed: bool,
    padding: u32,
    flush_on_write: bool,
    generate_index: bool,
    append_index: bool,
    dict: Option<StreamDict>,
    opts: EncodeOptions,
}

/// The dictionary that a writer encodes blocks with, and whether its streams name it by its ID
/// (chunk 0x22) or embed it (chunk 0x21).
#[derive(Clone)]
pub(super) struct StreamDict {
    pub(super) dict: Dict,
    pub(super) by_id: bool,
}

impl Default for WriterBuilder {
    fn default() -> Self {
        Self {
            block_size: DEFAULT_BLOCK_SIZE,
            level: block::Level::Balanced,
            uncompressed: false,
            padding: 0,
            flush_on_write: false,
            generate_index: true,
            append_index: false,
            dict: None,
            opts: EncodeOptions::new(),
        }
    }
}

impl WriterBuilder {
    /// New builder with defaults matching Go's `NewWriter`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the maximum uncompressed block size.  Must lie in
    /// `[MIN_BLOCK_SIZE, MAX_BLOCK_SIZE]`; validated by [`build`](Self::build).
    ///
    /// With a [dictionary](Self::dict), blocks hold this size minus the size of its content
    /// ([`Dict::content_size`]), so decoders need the same memory as without one. The size must
    /// be larger than the content: for blocks of 64 KiB after 128 KiB of content, it is 192 KiB.
    pub fn block_size(mut self, n: usize) -> Self {
        self.block_size = n;
        self
    }

    /// Encode blocks with the dictionary `d`, at every level, and embed it in the stream without
    /// its comment (chunk 0x21), so readers need nothing else to decode the stream. Blocks get
    /// smaller, as described at [`block_size`](Self::block_size). Equivalent to Go's `WriterDict`.
    ///
    /// Streams with a dictionary need a decoder for MinLZ format specification v1.2 or later.
    /// Their indexes list the stream, in chunk 0x41 (`SPEC_DICT.md` 3.4).
    pub fn dict(mut self, d: Dict) -> Self {
        self.dict = Some(StreamDict {
            dict: d,
            by_id: false,
        });
        self
    }

    /// Like [`dict`](Self::dict), but the stream only names the dictionary by its ID (chunk 0x22),
    /// so readers must be given it, see [`ReaderBuilder::dicts`](super::ReaderBuilder::dicts),
    /// also when an earlier stream in the same file embeds it. Equivalent to Go's `WriterDictID`.
    pub fn dict_by_id(mut self, d: Dict) -> Self {
        self.dict = Some(StreamDict {
            dict: d,
            by_id: true,
        });
        self
    }

    /// Set the compression level.
    /// The SIMD levels write SIMD chunks, which need a decoder for MinLZ format specification
    /// v1.1 or later.
    pub fn level(mut self, level: block::Level) -> Self {
        self.level = level;
        self.uncompressed = false;
        self
    }

    /// Encode the blocks of the SIMD levels with the options `opts`, which trade a larger output
    /// for faster decompression. They replace the options of an earlier call, unlike Go's
    /// `WriterEncodeOptions`, which adds to them. A step out of range fails
    /// [`build`](Self::build).
    pub fn encode_options(mut self, opts: EncodeOptions) -> Self {
        self.opts = opts;
        self
    }

    /// Disable compression entirely; all blocks are emitted as 0x01
    /// uncompressed-data chunks.  Mirrors Go's `WriterUncompressed`.
    pub fn uncompressed(mut self) -> Self {
        self.uncompressed = true;
        self
    }

    /// Pad the total written size to a multiple of `n` bytes by emitting
    /// padding chunks (`0xfe`) at [`Writer::finish`] time.  `n == 0` or
    /// `n == 1` disables padding.  `n > MAX_BLOCK_SIZE` is rejected by
    /// [`build`](Self::build).
    pub fn padding(mut self, n: u32) -> Self {
        self.padding = if n <= 1 { 0 } else { n };
        self
    }

    /// Emit a block on every call to [`Write::write`].  Mirrors Go's
    /// `WriterFlushOnWrite`.  Less efficient — block size depends on the
    /// write size.
    pub fn flush_on_write(mut self) -> Self {
        self.flush_on_write = true;
        self
    }

    /// Toggle in-memory index generation.  Default is `true` so that
    /// [`Writer::close_index`] can return an index after writing.  Set to
    /// `false` for streaming output that never needs an index (matches Go
    /// `WriterCreateIndex`).  If [`append_index`](Self::append_index) is also
    /// requested, the index is generated regardless of this flag.
    pub fn generate_index(mut self, b: bool) -> Self {
        self.generate_index = b;
        self
    }

    /// Append the index chunk to the end of the stream when finishing.
    /// Implies index generation.  Mirrors Go `WriterAddIndex(true)`.
    pub fn append_index(mut self) -> Self {
        self.generate_index = true;
        self.append_index = true;
        self
    }

    /// Consume the builder and wrap `w` in a [`Writer`].
    ///
    /// # Errors
    /// [`io::ErrorKind::InvalidInput`] carrying an [`Error::Config`] if `block_size` is outside
    /// `[MIN_BLOCK_SIZE, MAX_BLOCK_SIZE]` or not larger than the content of the dictionary,
    /// `padding` exceeds `MAX_BLOCK_SIZE`, or a step of the encode options is out of range.
    pub fn build<W: Write>(self, w: W) -> io::Result<Writer<W>> {
        check_config(
            self.block_size,
            self.padding,
            self.dict.as_ref(),
            &self.opts,
        )?;
        Ok(Writer::with_builder(w, self))
    }
}

/// Streaming MinLZ writer.
///
/// Implements [`Write`] for arbitrary uncompressed input.  Call
/// [`Writer::finish`] to flush remaining data, emit the EOF chunk, and
/// recover the underlying sink.  Without `finish`, the stream is truncated
/// and the reader will fail with [`Error::Corrupt`].
pub struct Writer<W> {
    w: W,
    /// Buffered uncompressed input (filled up to `block_size`, then flushed), after the content of
    /// the dictionary, which blocks are encoded after.
    ibuf: Vec<u8>,
    /// Scratch for the chunk header + checksum + encoded block body; see [`encode_block`].
    obuf: Vec<u8>,
    /// The uncompressed size of blocks: the maximum block size less the content.
    block_size: usize,
    /// The maximum block size of the stream identifier.
    max_block: usize,
    dict: Option<StreamDict>,
    /// The size of the content in front of `ibuf`, 0 without a dictionary.
    cl: usize,
    level: block::Level,
    opts: EncodeOptions,
    uncompressed: bool,
    padding: u32,
    flush_on_write: bool,
    append_index: bool,
    /// `Some` when `generate_index` is enabled.  Receives one entry per
    /// block emitted (subject to the in-place spacing inside `Index::add`).
    index: Option<Index>,
    wrote_header: bool,
    uncomp_written: u64,
    comp_written: u64,
    err: Option<io::Error>,
}

impl<W: Write> Writer<W> {
    /// Wrap `w` with default options.
    pub fn new(w: W) -> Self {
        WriterBuilder::new()
            .build(w)
            .expect("default WriterBuilder options are always valid")
    }

    fn with_builder(w: W, b: WriterBuilder) -> Self {
        let mut ibuf = Vec::with_capacity(b.block_size);
        let cl = b.dict.as_ref().map_or(0, |sd| sd.dict.content_size());
        if let Some(sd) = &b.dict {
            ibuf.extend_from_slice(sd.dict.content().bytes());
        }
        let index = if b.generate_index || b.append_index {
            let mut idx = Index::default();
            let simd = simd_stream(b.level, b.uncompressed);
            reset_index(&mut idx, b.block_size, simd, b.dict.as_ref());
            Some(idx)
        } else {
            None
        };
        // Totals stay unknown (None) until `append_to` records them at close.
        Self {
            w,
            ibuf,
            obuf: Vec::new(),
            block_size: b.block_size - cl,
            max_block: b.block_size,
            dict: b.dict,
            cl,
            level: b.level,
            opts: b.opts,
            uncompressed: b.uncompressed,
            padding: b.padding,
            flush_on_write: b.flush_on_write,
            append_index: b.append_index,
            index,
            wrote_header: false,
            uncomp_written: 0,
            comp_written: 0,
            err: None,
        }
    }

    /// Reset the writer to wrap `w`, preserving options and buffers.
    pub fn reset(&mut self, w: W) {
        self.w = w;
        self.ibuf.truncate(self.cl);
        self.wrote_header = false;
        self.uncomp_written = 0;
        self.comp_written = 0;
        self.err = None;
        if let Some(idx) = self.index.as_mut() {
            let simd = simd_stream(self.level, self.uncompressed);
            reset_index(idx, self.max_block, simd, self.dict.as_ref());
        }
    }

    /// Uncompressed and compressed bytes of the blocks written to the sink so far. Input still
    /// buffered is not counted, so both are exact only after [`Write::flush`].
    pub fn written(&self) -> Written {
        Written {
            uncompressed: self.uncomp_written,
            compressed: self.comp_written,
        }
    }

    /// Borrow the underlying sink.
    pub fn get_ref(&self) -> &W {
        &self.w
    }

    /// Mutably borrow the underlying sink. Writing to it directly corrupts the stream.
    pub fn get_mut(&mut self) -> &mut W {
        &mut self.w
    }

    /// Add a user chunk (`id` in `0x80..=0xfd`) to the stream.  Any pending
    /// buffered input is flushed first so that user chunks appear in the
    /// stream at the position the caller invoked the method.
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidInput`] if `id` is out of range or
    /// `data.len() > MAX_USER_CHUNK_SIZE`.  Other errors come from the
    /// underlying sink.
    pub fn add_user_chunk(&mut self, id: u8, data: &[u8]) -> io::Result<()> {
        if !(MIN_USER_SKIPPABLE_CHUNK..=MAX_USER_NON_SKIPPABLE_CHUNK).contains(&id) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("user-chunk id 0x{id:02x} out of range"),
            ));
        }
        if data.len() > MAX_USER_CHUNK_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "user-chunk exceeds maximum size",
            ));
        }
        if let Some(e) = &self.err {
            return Err(clone_io_err(e));
        }
        self.flush_ibuf()?;
        self.ensure_header()?;
        let mut hdr = [0u8; CHUNK_HEADER_SIZE];
        put_chunk_header(&mut hdr, id, data.len());
        self.write_all_tracked(&hdr)?;
        self.write_all_tracked(data)?;
        Ok(())
    }

    /// Flush remaining buffered data, emit the EOF marker (and any
    /// configured padding), and return the underlying sink.
    ///
    /// When [`WriterBuilder::append_index`] is set, the index chunk is
    /// emitted *after* padding (matches Go `writer.go:closeIndex`).
    pub fn finish(mut self) -> io::Result<W> {
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        let _ = self.close_inner(self.append_index)?;
        Ok(self.w)
    }

    /// Like [`Self::finish`] but also returns the encoded index bytes.
    /// Requires `generate_index` (the default) to have been left enabled. An empty stream has
    /// nothing to seek to, so its index is empty, as Go's `CloseIndex` returns none.
    pub fn close_index(mut self) -> io::Result<(W, Vec<u8>)> {
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        if self.index.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "minlz: close_index called but generate_index is false",
            ));
        }
        let index = self.close_inner(true)?;
        Ok((self.w, index))
    }

    /// Shared close path used by both [`Self::finish`] and
    /// [`Self::close_index`].  `build_index` controls whether the
    /// in-memory index is materialized into bytes (and, when
    /// `append_index = true`, written to the stream after padding).
    fn close_inner(&mut self, build_index: bool) -> io::Result<Vec<u8>> {
        self.flush_ibuf()?;
        // An empty stream is the EOF chunk alone, as Go writes it.
        self.emit_eof()?;

        let mut index_bytes = Vec::new();
        let mut padding = pad_size(self.comp_written, self.padding);
        // An empty stream has nothing to seek to.
        if build_index && self.uncomp_written > 0 {
            // `build_index` implies `generate_index` (set true
            // for finish() only via `append_index = true` and for
            // close_index() only after the `is_none()` guard above).
            let idx = self
                .index
                .as_mut()
                .expect("build_index implies generate_index");
            padding = index_with_padding(
                idx,
                &mut index_bytes,
                self.uncomp_written,
                self.comp_written,
                self.padding,
                self.append_index,
            )?;
        }
        let res = write_padding(&mut self.w, padding);
        self.track(res, padding)?;
        if self.append_index && !index_bytes.is_empty() {
            self.write_all_tracked(&index_bytes)?;
        }

        self.w.flush()?;
        Ok(index_bytes)
    }

    /// Writes the chunks that start the stream, once: the identifier, and the dictionary chunk.
    fn ensure_header(&mut self) -> io::Result<()> {
        if !self.wrote_header {
            let simd = simd_stream(self.level, self.uncompressed);
            self.write_all_tracked(&stream_start(self.max_block, simd, self.dict.as_ref()))?;
            if let Some(sd) = self.dict.as_ref().filter(|sd| !sd.by_id) {
                let d = sd.dict.clone();
                self.write_all_tracked(d.bare())?;
            }
            self.wrote_header = true;
        }
        Ok(())
    }

    /// Flush the contents of `ibuf`, at most one block, as a chunk.
    fn flush_ibuf(&mut self) -> io::Result<()> {
        if self.ibuf.len() == self.cl {
            return Ok(());
        }
        self.ensure_header()?;
        // Take ownership so we can borrow self mutably for emit_block.
        let mut buf = std::mem::take(&mut self.ibuf);
        let res = self.emit_block(&buf);
        buf.truncate(self.cl);
        self.ibuf = buf;
        res
    }

    /// Emit `data` as one or more block chunks, chunking at `block_size`.
    fn write_blocks(&mut self, mut data: &[u8]) -> io::Result<()> {
        while !data.is_empty() {
            let (block, rest) = data.split_at(data.len().min(self.block_size));
            if self.cl > 0 {
                // Blocks are encoded after the content, so they're copied behind it.
                debug_assert_eq!(self.ibuf.len(), self.cl);
                self.ibuf.extend_from_slice(block);
                self.flush_ibuf()?;
            } else {
                self.ensure_header()?;
                self.emit_block(block)?;
            }
            data = rest;
        }
        Ok(())
    }

    /// Emit the block `src[cl..]`, after the content in `src`, as a compressed chunk (0x02 or
    /// 0x10) or a 0x01 uncompressed-data chunk, depending on whether compression wins.
    fn emit_block(&mut self, src: &[u8]) -> io::Result<()> {
        let block = &src[self.cl..];
        if let Some(idx) = self.index.as_mut() {
            idx.add(self.comp_written, self.uncomp_written)?;
        }
        let n = if self.uncompressed {
            0
        } else {
            let d = self.dict.as_ref().map(|sd| &sd.dict);
            encode_block(&mut self.obuf, src, self.level, d, &self.opts)?
        };
        if n > 0 {
            // Borrow obuf separately so write_all_tracked can use self.w.
            let chunk = std::mem::take(&mut self.obuf);
            let res = self.write_all_tracked(&chunk[..n]);
            self.obuf = chunk;
            res?;
        } else {
            let mut hdr = [0u8; CHUNK_HEADER_SIZE + CHECKSUM_SIZE];
            put_uncompressed_header(&mut hdr, block);
            self.write_all_tracked(&hdr)?;
            self.write_all_tracked(block)?;
        }
        self.uncomp_written += block.len() as u64;
        Ok(())
    }

    fn emit_eof(&mut self) -> io::Result<()> {
        let mut tmp = [0u8; CHUNK_HEADER_SIZE + MAX_VARINT_LEN_64];
        let n = put_uvarint(&mut tmp[CHUNK_HEADER_SIZE..], self.uncomp_written);
        put_chunk_header(&mut tmp, CHUNK_TYPE_EOF, n);
        self.write_all_tracked(&tmp[..CHUNK_HEADER_SIZE + n])
    }

    fn write_all_tracked(&mut self, p: &[u8]) -> io::Result<()> {
        let res = self.w.write_all(p);
        self.track(res, p.len() as u64)
    }

    /// Counts `n` bytes written if `res` is ok, and else keeps the error.
    fn track(&mut self, res: io::Result<()>, n: u64) -> io::Result<()> {
        match res {
            Ok(()) => {
                self.comp_written += n;
                Ok(())
            }
            Err(e) => {
                let cloned = clone_io_err(&e);
                self.err = Some(e);
                Err(cloned)
            }
        }
    }
}

impl<W: Write> Write for Writer<W> {
    fn write(&mut self, p: &[u8]) -> io::Result<usize> {
        if let Some(e) = &self.err {
            return Err(clone_io_err(e));
        }
        if p.is_empty() {
            return Ok(0);
        }
        if self.flush_on_write {
            // Treat the whole call as a single block (chunked at block_size
            // if larger).
            self.write_blocks(p)?;
            return Ok(p.len());
        }
        let mut written = 0;
        let mut p = p;
        // Drain into ibuf until it's full, then emit; if ibuf is empty and
        // the input is at least block_size, bypass the copy, unless blocks follow a content.
        while !p.is_empty() {
            let free = self.block_size - (self.ibuf.len() - self.cl);
            if self.cl == 0 && self.ibuf.is_empty() && p.len() >= self.block_size {
                let n = p.len() - (p.len() % self.block_size);
                let n = n.min(p.len());
                // Emit whole blocks directly from `p`.
                self.write_blocks(&p[..n])?;
                written += n;
                p = &p[n..];
                continue;
            }
            let take = p.len().min(free);
            self.ibuf.extend_from_slice(&p[..take]);
            written += take;
            p = &p[take..];
            if take == free {
                self.flush_ibuf()?;
            }
        }
        Ok(written)
    }

    /// Flush buffered input as full-or-partial blocks.  Does **not** emit
    /// the EOF marker — call [`Writer::finish`] for that.
    fn flush(&mut self) -> io::Result<()> {
        if let Some(e) = &self.err {
            return Err(clone_io_err(e));
        }
        self.flush_ibuf()?;
        self.w.flush()
    }
}

/// Reports whether a stream written at `level` has SIMD chunks, and so the flag in its
/// identifier (Go `isSIMDLevel(w.level)`).
pub(super) fn simd_stream(level: block::Level, uncompressed: bool) -> bool {
    !uncompressed && level.is_simd()
}

/// Checks the options that both writers take (`block_size`, `padding`, `dict`, `opts`).
pub(super) fn check_config(
    block_size: usize,
    padding: u32,
    dict: Option<&StreamDict>,
    opts: &EncodeOptions,
) -> io::Result<()> {
    opts.check().map_err(Error::Config)?;
    if !(MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE).contains(&block_size) {
        return Err(Error::Config("block_size must be in [MIN_BLOCK_SIZE, MAX_BLOCK_SIZE]").into());
    }
    if padding as usize > MAX_BLOCK_SIZE {
        return Err(Error::Config("padding must be ≤ MAX_BLOCK_SIZE").into());
    }
    if let Some(sd) = dict {
        // Go: "block size too small for a dictionary content".
        if block_size <= sd.dict.content_size() {
            return Err(
                Error::Config("block_size must be larger than the dictionary content").into(),
            );
        }
    }
    Ok(())
}

/// Resets `idx` for a stream of a writer with the maximum block size `max_block`, whose blocks
/// hold `max_block` less the content of `dict`, which sets the spacing of the entries, as in Go.
/// With a dictionary the index lists the stream, at offset 0, so it is written as a 0x41 chunk
/// (`SPEC_DICT.md` 3.4, Go `Writer.Reset`): every entry is in the stream, after its dictionary
/// chunk.
pub(super) fn reset_index(
    idx: &mut Index,
    max_block: usize,
    simd: bool,
    dict: Option<&StreamDict>,
) {
    idx.reset(max_block - dict.map_or(0, |sd| sd.dict.content_size()));
    if let Some(sd) = dict {
        let id = make_dict_stream_header(max_block, simd);
        let mut s = StreamInfo::new(0, &id[CHUNK_HEADER_SIZE + MAGIC_BODY.len()..])
            .expect("the writer's stream identifier is valid");
        let size = if sd.by_id {
            0
        } else {
            CHUNK_HEADER_SIZE + sd.dict.bare().len()
        };
        s.set_dict(sd.dict.id(), size);
        idx.list_stream(s);
    }
}

/// Returns the size of the padding after `written` bytes that makes them a multiple of `pad`, 0
/// or at least a chunk header (Go `calcSkippableFrame`). A `pad` below 2 pads nothing.
pub(super) fn pad_size(written: u64, pad: u32) -> u64 {
    let pad = pad as u64;
    if pad < 2 || written.is_multiple_of(pad) {
        return 0;
    }
    let mut n = pad - written % pad;
    while n < CHUNK_HEADER_SIZE as u64 {
        n += pad;
    }
    n
}

/// Writes the index `idx` of a stream of `uncomp` bytes, which is `written` bytes compressed, to
/// `dst`, and returns the size of the padding that goes before the index (Go `closeIndex`). The
/// compressed size in the index counts the padding (`SPEC.md` 4.12.1); padding that makes that
/// size, and so the index, longer is then for the longer index. With `appended`, the stream ends
/// with the index, which the padding then aligns.
pub(super) fn index_with_padding(
    idx: &mut Index,
    dst: &mut Vec<u8>,
    uncomp: u64,
    written: u64,
    pad: u32,
    appended: bool,
) -> io::Result<u64> {
    let mut comp = written;
    idx.append_to(dst, Some(uncomp), Some(comp))?;
    let mut n = 0;
    while pad > 1 && dst.len() != n {
        n = dst.len();
        let end = written + if appended { n as u64 } else { 0 };
        comp = written + pad_size(end, pad);
        dst.clear();
        idx.append_to(dst, Some(uncomp), Some(comp))?;
        while dst.len() < n {
            // Whole units keep the alignment, and at least 4 bytes leave room for a chunk header.
            let pad = pad as u64;
            comp += pad * (CHUNK_HEADER_SIZE as u64).div_ceil(pad);
            dst.clear();
            idx.append_to(dst, Some(uncomp), Some(comp))?;
        }
    }
    Ok(comp - written)
}

/// Writes `n` bytes of padding chunks to `w`, in two chunks where one can't hold them (Go
/// `closeIndex`). `n` is 0 or at least a chunk header.
pub(super) fn write_padding<W: Write>(w: &mut W, mut n: u64) -> io::Result<()> {
    let zeros = [0u8; 4096];
    while n > 0 {
        let mut add = n;
        if add >= (MAX_BLOCK_SIZE + CHUNK_HEADER_SIZE) as u64 {
            add /= 2;
        }
        let body = add as usize - CHUNK_HEADER_SIZE;
        let mut hdr = [0u8; CHUNK_HEADER_SIZE];
        put_chunk_header(&mut hdr, CHUNK_TYPE_PADDING, body);
        w.write_all(&hdr)?;
        // Zeros in pieces rather than a body-sized Vec (bodies can be up to MAX_BLOCK_SIZE).
        let mut left = body;
        while left > 0 {
            let k = left.min(zeros.len());
            w.write_all(&zeros[..k])?;
            left -= k;
        }
        n -= add;
    }
    Ok(())
}

/// Returns the chunks that start a stream with the maximum block size `max_block` (Go
/// `startStream`): the stream identifier, and with a dictionary the dictionary chunk, without the
/// dictionary that a 0x21 chunk embeds, [`Dict::bare`], which follows them.
pub(super) fn stream_start(max_block: usize, simd: bool, dict: Option<&StreamDict>) -> Vec<u8> {
    let Some(sd) = dict else {
        return make_stream_header(max_block, simd).to_vec();
    };
    let mut b = make_dict_stream_header(max_block, simd).to_vec();
    let at = b.len();
    b.resize(at + CHUNK_HEADER_SIZE, 0);
    if sd.by_id {
        put_chunk_header(&mut b[at..], CHUNK_TYPE_DICT_ID, DICT_ID_SIZE);
        b.extend_from_slice(&sd.dict.id().to_le_bytes());
    } else {
        put_chunk_header(&mut b[at..], CHUNK_TYPE_DICT, sd.dict.bare().len());
    }
    b
}

/// Writes the block `src[cl..]` as a compressed chunk to the start of `dst` and returns the chunk
/// size, or 0 if it doesn't compress (Go `Writer.encodeBlock`). With `dict`, `src` starts with its
/// content, of `cl` bytes, else `cl` is 0. `dst` keeps its length, which only grows, so
/// [`block::encode_chunk_body`] reuses its bytes. SIMD blocks take the options `opts`.
pub(super) fn encode_block(
    dst: &mut Vec<u8>,
    src: &[u8],
    level: block::Level,
    dict: Option<&Dict>,
    opts: &EncodeOptions,
) -> io::Result<usize> {
    let simd = simd_stream(level, false);
    let check = if simd { SIMD_HASH_SIZE } else { CHECKSUM_SIZE };
    let at = CHUNK_HEADER_SIZE + check;
    let (n, chunk) = match dict {
        None => {
            let n = block::encode_chunk_body(dst, at, src, level, opts).map_err(Error::Block)?;
            (
                n,
                if simd {
                    ChunkBlock::Simd
                } else {
                    ChunkBlock::MinLz
                },
            )
        }
        Some(d) => {
            block::encode_chunk_body_dict(dst, at, src, d, level, opts).map_err(Error::Block)?
        }
    };
    if n == 0 {
        return Ok(0);
    }
    let block = &src[dict.map_or(0, Dict::content_size)..];
    // The identifier allows SIMD chunks at the SIMD levels only.
    debug_assert!(simd || chunk == ChunkBlock::MinLz);
    let mut sum = [0; SIMD_HASH_SIZE];
    let (typ, sum) = match chunk {
        ChunkBlock::Simd => {
            sum = xxh3::hash(block).to_le_bytes();
            (CHUNK_TYPE_MINLZ_SIMD, &sum[..])
        }
        ChunkBlock::MinLz => {
            sum[..CHECKSUM_SIZE].copy_from_slice(&masked_crc32c(block).to_le_bytes());
            (CHUNK_TYPE_MINLZ_COMPRESSED_DATA, &sum[..CHECKSUM_SIZE])
        }
    };
    if sum.len() != check {
        // A MinLZ block at a SIMD level: the body moves to after the shorter checksum.
        dst.copy_within(at..at + n, CHUNK_HEADER_SIZE + sum.len());
    }
    dst[CHUNK_HEADER_SIZE..][..sum.len()].copy_from_slice(sum);
    let n = sum.len() + n;
    put_chunk_header(dst, typ, n);
    Ok(CHUNK_HEADER_SIZE + n)
}

/// Writes the header of a chunk with `n` bytes of content to `dst`.
pub(super) fn put_chunk_header(dst: &mut [u8], chunk_type: u8, n: usize) {
    dst[0] = chunk_type;
    dst[1] = n as u8;
    dst[2] = (n >> 8) as u8;
    dst[3] = (n >> 16) as u8;
}

/// Writes the chunk header and checksum of an uncompressed chunk with `src` to `dst`.
pub(super) fn put_uncompressed_header(
    dst: &mut [u8; CHUNK_HEADER_SIZE + CHECKSUM_SIZE],
    src: &[u8],
) {
    dst[CHUNK_HEADER_SIZE..].copy_from_slice(&masked_crc32c(src).to_le_bytes());
    put_chunk_header(dst, CHUNK_TYPE_UNCOMPRESSED_DATA, CHECKSUM_SIZE + src.len());
}

fn clone_io_err(e: &io::Error) -> io::Error {
    io::Error::new(e.kind(), e.to_string())
}

#[cfg(test)]
pub(crate) mod tests;
