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

//! MinLZ stream index: build, encode, decode, and seek.
//!
//! Mirrors `index.go` from the Go reference.  Public offsets are `u64`
//! (they are byte positions, never negative); the wire format still
//! delta-encodes them as signed zigzag varints, so signed arithmetic is
//! confined to the codec internals here.
//!
//! Wire format: `SPEC.md` §4.12, and for indexes that list streams (chunk 0x41) `SPEC_DICT.md` 3.4.

use core::fmt;
use std::io::{self, Read, Seek, SeekFrom};

use crate::block::simd;
use crate::dict::{
    Dict, IdDisplay, MINLZ_DICT_BLOCK_TYPE, MINLZ_PHRASE_BLOCK_TYPE, SIMD_DICT_BLOCK_TYPE,
    SIMD_PHRASE_BLOCK_TYPE,
};
use crate::stream::{
    Error as StreamError, MAX_BLOCK_SIZE, MAX_STREAM_ID_LEN, MAX_USER_CHUNK_SIZE, non_skippable,
    parse_stream_id,
};

/// Errors from index parsing and construction. The public API returns them as [`io::Error`]s:
/// `Truncated` → `UnexpectedEof`, `BadFormat` → `Unsupported`, `Invalid` → `InvalidData`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Error {
    /// The index data ended mid-parse (truncated chunk, varint, or trailer).
    Truncated,
    /// Not a MinLZ index: wrong chunk type, header, or trailer.
    BadFormat(&'static str),
    /// A decoded field violated an invariant: out of range, non-monotonic,
    /// negative, or too many entries.
    Invalid(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated => f.write_str("minlz index: truncated"),
            Error::BadFormat(m) => write!(f, "minlz index: {m}"),
            Error::Invalid(m) => write!(f, "minlz index: {m}"),
        }
    }
}

impl From<Error> for io::Error {
    fn from(e: Error) -> io::Error {
        match e {
            Error::Truncated => {
                io::Error::new(io::ErrorKind::UnexpectedEof, "minlz index: truncated")
            }
            Error::BadFormat(m) => {
                io::Error::new(io::ErrorKind::Unsupported, format!("minlz index: {m}"))
            }
            Error::Invalid(m) => {
                io::Error::new(io::ErrorKind::InvalidData, format!("minlz index: {m}"))
            }
        }
    }
}

/// Specialized [`Result`] for index operations.
pub(crate) type Result<T> = core::result::Result<T, Error>;

/// MinLZ index chunk ID.
pub const CHUNK_TYPE_INDEX: u8 = 0x40;
/// Chunk ID of indexes that list streams, as indexes of streams with dictionaries do
/// (`SPEC_DICT.md` 3.4).
pub const CHUNK_TYPE_INDEX_DICT: u8 = 0x41;
/// Legacy S2 / Snappy index chunk ID.  Accepted on [`Index::load`]
/// but never emitted.
pub const LEGACY_INDEX_CHUNK: u8 = 0x99;

const INDEX_HEADER: &[u8; 6] = b"s2idx\x00";
const INDEX_TRAILER: &[u8; 6] = b"\x00xdi2s";
const INDEX_DICT_HEADER: &[u8; 6] = b"mZIDx\x00";
const INDEX_DICT_TRAILER: &[u8; 6] = b"\x00xDIZm";
const MAX_INDEX_ENTRIES: usize = 1 << 16;
/// The most streams an index lists.
const MAX_INDEX_STREAMS: usize = 1 << 17;
const MIN_INDEX_DIST: u64 = 1 << 20;
const SKIPPABLE_FRAME_HEADER: usize = 4;
const MAX_VARINT_LEN_64: usize = 10;

// Chunk-type values mirrored locally so this module stays free of cross-
// module visibility tweaks.  Wire-format constants, not behavior.
const CHUNK_TYPE_LEGACY_COMPRESSED_DATA: u8 = 0x00;
const CHUNK_TYPE_UNCOMPRESSED_DATA: u8 = 0x01;
const CHUNK_TYPE_MINLZ_COMPRESSED_DATA: u8 = 0x02;
const CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC: u8 = 0x03;
const CHUNK_TYPE_MINLZ_SIMD: u8 = 0x10;
const CHUNK_TYPE_EOF: u8 = 0x20;
const CHUNK_TYPE_DICT: u8 = 0x21;
const CHUNK_TYPE_DICT_ID: u8 = 0x22;
const CHUNK_TYPE_SEARCH_INFO: u8 = 0x44;
const CHUNK_TYPE_REMOTE_BLOCK_REF: u8 = 0x47;
const CHUNK_TYPE_STREAM_IDENTIFIER: u8 = 0xff;
const CHUNK_HEADER_SIZE: usize = 4;
const CHECKSUM_SIZE: usize = 4;
const SIMD_HASH_SIZE: usize = 8;
const DICT_ID_SIZE: usize = 8;
const STREAM_FLAG_EXT: u8 = 1 << 7;
const MAGIC_BODY_MINLZ: &[u8] = b"MinLz";
const MAGIC_BODY_S2: &[u8] = b"S2sTwO";
const MAGIC_BODY_SNAPPY: &[u8] = b"sNaPpY";
const MAGIC_BODY_LEN: usize = 6;
/// The longest identifier a [`StreamInfo`] holds: the stream info byte and its extension bytes.
const MAX_ID_LEN: usize = MAX_STREAM_ID_LEN - MAGIC_BODY_MINLZ.len();

/// Pair of `(compressed, uncompressed)` stream offsets, in bytes from the
/// start of the stream.  Sorted ascending by both fields inside an [`Index`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OffsetPair {
    /// Compressed stream offset, counted from the first byte of the stream.
    pub compressed: u64,
    /// Uncompressed offset corresponding to the same point in the stream.
    pub uncompressed: u64,
}

/// A stream that an index lists (`SPEC_DICT.md` 3.4): where its stream identifier is, what the
/// identifier says, and the dictionary chunk after it. A decoder that starts at an entry of the
/// stream reads them first, and checks that they are what the index lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamInfo {
    offset: u64,
    max_block_size: usize,
    simd: bool,
    has_dict: bool,
    dict_id: u64,
    /// The size of the 0x21 chunk, its header included, or 0 for a 0x22 chunk.
    dict_size: u32,
    /// The stream info byte and the extension bytes, `id_len` of them; none for the S2 and
    /// Snappy streams that [`index_stream`] tracks, which no index lists.
    id: [u8; MAX_ID_LEN],
    id_len: u8,
}

impl StreamInfo {
    /// The stream at compressed offset `offset` whose identifier holds the stream info and
    /// extension bytes `id`, without a dictionary chunk yet (Go `newStreamInfo`).
    pub(crate) fn new(offset: u64, id: &[u8]) -> Result<StreamInfo> {
        debug_assert!(!id.is_empty());
        if id.len() > MAX_ID_LEN {
            return Err(Error::BadFormat("stream identifier of a later version"));
        }
        let mut body = [0; MAX_STREAM_ID_LEN];
        body[..MAGIC_BODY_MINLZ.len()].copy_from_slice(MAGIC_BODY_MINLZ);
        body[MAGIC_BODY_MINLZ.len()..][..id.len()].copy_from_slice(id);
        let sid =
            parse_stream_id(&body[..MAGIC_BODY_MINLZ.len() + id.len()]).map_err(|e| match e {
                StreamError::Unsupported => {
                    Error::BadFormat("stream identifier of a later version")
                }
                _ => Error::Invalid("bad stream identifier"),
            })?;
        let mut s = StreamInfo::unnamed(offset);
        s.id[..id.len()].copy_from_slice(id);
        s.id_len = id.len() as u8;
        (s.max_block_size, s.simd, s.has_dict) = (sid.max_block, sid.simd, sid.dict);
        Ok(s)
    }

    /// A stream at `offset` without a MinLZ identifier, an S2 or Snappy stream.
    fn unnamed(offset: u64) -> StreamInfo {
        StreamInfo {
            offset,
            max_block_size: MAX_BLOCK_SIZE,
            simd: false,
            has_dict: false,
            dict_id: 0,
            dict_size: 0,
            id: [0; MAX_ID_LEN],
            id_len: 0,
        }
    }

    /// Sets the dictionary chunk of a stream with the dictionary flag: the dictionary `id`, and
    /// the size of a 0x21 chunk with its header, or 0 for a 0x22 chunk.
    pub(crate) fn set_dict(&mut self, id: u64, chunk_size: usize) {
        debug_assert!(self.has_dict && chunk_size <= CHUNK_HEADER_SIZE + MAX_USER_CHUNK_SIZE);
        (self.dict_id, self.dict_size) = (id, chunk_size as u32);
    }

    /// The compressed offset of the stream identifier.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// The maximum block size of the stream identifier.
    pub fn max_block_size(&self) -> usize {
        self.max_block_size
    }

    /// Whether the stream may hold SIMD blocks.
    pub fn simd(&self) -> bool {
        self.simd
    }

    /// The ID of the stream's dictionary, whose chunk follows the stream identifier, or `None`
    /// if the stream has no dictionary.
    pub fn dict_id(&self) -> Option<u64> {
        self.has_dict.then_some(self.dict_id)
    }

    /// The size of the chunk (0x21) that embeds the stream's dictionary, its 4-byte header
    /// included, or `None` if the stream names its dictionary by its ID (chunk 0x22) or has none.
    pub fn dict_chunk_size(&self) -> Option<usize> {
        (self.dict_size > 0).then_some(self.dict_size as usize)
    }

    /// The stream info byte and the extension bytes of the stream identifier, as stored
    /// (`SPEC.md` 4.1).
    pub fn identifier(&self) -> &[u8] {
        &self.id[..self.id_len as usize]
    }

    /// The size of the identifier chunk and the dictionary chunk, chunk headers included: an
    /// entry at the identifier decodes from this far after it.
    pub(crate) fn start_len(&self) -> u64 {
        let mut n = CHUNK_HEADER_SIZE + MAGIC_BODY_MINLZ.len() + self.id_len as usize;
        if self.dict_size > 0 {
            n += self.dict_size as usize;
        } else if self.has_dict {
            n += CHUNK_HEADER_SIZE + DICT_ID_SIZE;
        }
        n as u64
    }
}

/// An entry of an index, where decoding can start, from [`Index::find_entry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct IndexEntry<'a> {
    /// Compressed offset of the entry.
    pub compressed: u64,
    /// Uncompressed offset of the entry.
    pub uncompressed: u64,
    /// The stream of the entry in [`Index::streams`], which decoding from the entry starts with:
    /// its identifier and dictionary chunk come first (`SPEC_DICT.md` 3.4). `None` for indexes
    /// that list no streams, and for the implicit entry at 0, 0, as for those of the indexes
    /// that [`Index::load_stream`] joins, at the start of their data.
    pub stream: Option<&'a StreamInfo>,
}

/// Where the data of an index that [`Index::load_stream`] joined starts, and whether that index
/// lists no streams: entries there decode as those of such indexes do.
#[derive(Debug, Clone, Copy)]
struct IndexLink {
    c: u64,
    lenient: bool,
}

/// MinLZ stream index.
///
/// Built incrementally by the writer (one `(compressed, uncompressed)` pair
/// every ~`est_block_uncomp` bytes) or recovered from the end of an
/// existing stream via [`Index::load_stream`] / [`Index::load`].
///
/// The entries are kept sorted ascending by both offsets; the fields are
/// private to preserve that invariant ([`find`](Self::find) relies on it).
#[derive(Debug, Clone, Default)]
pub struct Index {
    /// Total uncompressed size, or `None` if unknown (still being built).
    total_uncompressed: Option<u64>,
    /// Total compressed size, or `None` if unknown (e.g. padded streams).
    total_compressed: Option<u64>,
    /// Index entries.  Sorted ascending by both offsets.
    offsets: Vec<OffsetPair>,
    est_block_uncomp: u64,
    /// The streams the index lists, ascending by offset: the stream of each stored entry, and
    /// maybe others.
    streams: Vec<StreamInfo>,
    /// Set if the index lists streams, which chunk 0x41 stores, also if it lists none.
    list_streams: bool,
    /// The indexes that `load_stream` joined, by offset, if one of them lists streams.
    links: Vec<IndexLink>,
}

impl Index {
    /// Empty index.
    pub fn new() -> Self {
        Self::default()
    }

    /// Total uncompressed size, once known (after [`load`](Self::load) /
    /// [`load_stream`](Self::load_stream) or [`append_to`](Self::append_to)).
    pub fn total_uncompressed(&self) -> Option<u64> {
        self.total_uncompressed
    }

    /// Total compressed size, once known.  `None` for padded streams.
    pub fn total_compressed(&self) -> Option<u64> {
        self.total_compressed
    }

    /// The index entries, ascending by offset.
    pub fn offsets(&self) -> &[OffsetPair] {
        &self.offsets
    }

    /// The streams that the index lists, ascending by offset: the stream of each stored entry,
    /// and maybe others. Indexes of streams with dictionaries list them (chunk 0x41,
    /// `SPEC_DICT.md` 3.4); other indexes (chunk 0x40) list none.
    pub fn streams(&self) -> &[StreamInfo] {
        &self.streams
    }

    /// Reset to an empty index ready to receive entries for a stream whose
    /// maximum block size is `max_block`.  Matches Go `Index.reset`.
    pub fn reset(&mut self, max_block: usize) {
        // Doubling 0 would never reach MIN_INDEX_DIST.
        let mut mb = (max_block as u64).max(1);
        while mb < MIN_INDEX_DIST {
            mb *= 2;
        }
        self.est_block_uncomp = mb;
        self.total_uncompressed = None;
        self.total_compressed = None;
        self.offsets.clear();
        self.streams.clear();
        self.list_streams = false;
        self.links.clear();
    }

    /// Lists the stream `s`, after those listed, so the index is stored in chunk 0x41. The writer
    /// lists the stream it writes when it has a dictionary (`SPEC_DICT.md` 3.4).
    pub(crate) fn list_stream(&mut self, s: StreamInfo) {
        debug_assert!(self.streams.last().is_none_or(|l| l.offset < s.offset));
        self.streams.push(s);
        self.list_streams = true;
    }

    /// Estimated uncompressed block size used by the delta encoder. Internal
    /// heuristic; test-only accessor (tests read it to verify the spacing).
    #[cfg(test)]
    fn est_block_uncomp(&self) -> u64 {
        self.est_block_uncomp
    }

    /// Append an entry to the index.  Entries *must* arrive in increasing
    /// order.
    ///
    /// Matches Go `Index.add`:
    /// * An offset below the last entry's is rejected ([`io::ErrorKind::InvalidData`]),
    ///   even where the entry would be skipped.
    /// * An entry at the last entry's uncompressed offset replaces its compressed
    ///   offset, so the index points at the block after the chunks before it.
    /// * If the uncompressed gap from the last entry is `< est_block_uncomp`,
    ///   the call is a no-op — used to thin the index during writing.
    /// * Otherwise a compressed offset equal to the last entry's is rejected
    ///   ([`io::ErrorKind::InvalidData`]), where Go accepts it.
    /// * After insertion, if the entry count would exceed 65 535, the
    ///   internal `reduce_light` shrinker doubles `est_block_uncomp` and
    ///   re-thins entries in place.
    pub fn add(&mut self, compressed: u64, uncompressed: u64) -> io::Result<()> {
        // The wire format encodes offsets as signed (zigzag) varints, so a
        // value past `i64::MAX` cannot round-trip. Reject it here rather than
        // silently wrapping at encode time.
        if compressed > i64::MAX as u64 || uncompressed > i64::MAX as u64 {
            return Err(Error::Invalid("offset exceeds i64 wire range").into());
        }
        if let Some(latest) = self.offsets.last_mut() {
            if latest.uncompressed > uncompressed {
                return Err(Error::Invalid("uncompressed offset decreased").into());
            }
            if latest.compressed > compressed {
                return Err(Error::Invalid("compressed offset decreased").into());
            }
            if uncompressed == latest.uncompressed {
                latest.compressed = compressed;
                return Ok(());
            }
            if uncompressed - latest.uncompressed < self.est_block_uncomp {
                return Ok(());
            }
            if latest.compressed == compressed {
                return Err(Error::Invalid("compressed offset not increasing").into());
            }
        }
        self.offsets.push(OffsetPair {
            compressed,
            uncompressed,
        });
        if self.offsets.len() > MAX_INDEX_ENTRIES {
            self.reduce_light();
        }
        Ok(())
    }

    /// The index entry at or before `uncompressed_offset` (the largest entry
    /// whose uncompressed offset is `<= offset`).  Decode from
    /// [`compressed`](OffsetPair::compressed), then discard
    /// `offset - uncompressed` bytes.  An empty index returns the zero pair;
    /// an offset past the last entry returns the last entry.  Maps Go
    /// `Index.Find` (callers wanting "distance from end" pass
    /// `total_uncompressed - dist`; bounds are enforced by the seek layer).
    ///
    /// # Example
    ///
    /// Read from an uncompressed offset of a stream that cannot seek, such as an HTTP body.
    /// The index tells which byte range of the stream to fetch:
    ///
    /// ```
    /// use std::io::{Read, Write};
    ///
    /// use minlz::Index;
    /// use minlz::stream::{ReaderBuilder, WriterBuilder};
    ///
    /// // 100,000 lines of 13 bytes: "line 0000000\n", "line 0000001\n", ...
    /// let text: String = (0..100_000).map(|i| format!("line {i:07}\n")).collect();
    ///
    /// // `close_index` returns the index apart from the stream, to store elsewhere.
    /// let mut w = WriterBuilder::new().block_size(64 << 10).build(Vec::new())?;
    /// w.write_all(text.as_bytes())?;
    /// let (stream, index_bytes) = w.close_index()?;
    ///
    /// let mut index = Index::new();
    /// index.load(&index_bytes)?;
    /// let want = 70_000 * 13;
    /// let start = index.find(want);
    ///
    /// // Fetch the stream from `start.compressed` on, for example with an HTTP range request.
    /// let part = &stream[start.compressed as usize..];
    ///
    /// // The part starts at a block, without the stream identifier.
    /// let mut r = ReaderBuilder::new().ignore_stream_id().build(part)?;
    /// r.skip(want - start.uncompressed)?;
    /// let mut line = [0; 13];
    /// r.read_exact(&mut line)?;
    /// assert_eq!(&line, b"line 0070000\n");
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn find(&self, uncompressed_offset: u64) -> OffsetPair {
        self.entry_number(uncompressed_offset)
            .map_or_else(OffsetPair::default, |n| self.offsets[n])
    }

    /// The number of the entry that [`find`](Self::find) finds, or `None` for the implicit
    /// entry at 0, 0 (Go `Index.find`).
    fn entry_number(&self, uncompressed_offset: u64) -> Option<usize> {
        if self.offsets.len() > 200 {
            // An index may omit the (0, 0) entry; it is still implied.
            return self
                .offsets
                .partition_point(|p| p.uncompressed <= uncompressed_offset)
                .checked_sub(1);
        }
        self.offsets
            .iter()
            .take_while(|p| p.uncompressed <= uncompressed_offset)
            .count()
            .checked_sub(1)
    }

    /// The entry that [`find`](Self::find) finds for `uncompressed_offset`, with its stream if
    /// the index lists streams. A decoder that starts at an entry with a stream first reads the
    /// stream identifier and the dictionary chunk at the offset of the stream, and checks that
    /// they are what the index lists (`SPEC_DICT.md` 3.4).
    ///
    /// Equivalent to Go's `Index.FindEntry`, with offsets past the end clamped as by `find`.
    ///
    /// # Errors
    /// [`io::ErrorKind::InvalidData`] if the index lists streams, but none for the entry. Loaded
    /// indexes always list it; entries [`add`](Self::add)ed before the first listed stream don't
    /// have one.
    pub fn find_entry(&self, uncompressed_offset: u64) -> io::Result<IndexEntry<'_>> {
        let Some(n) = self.entry_number(uncompressed_offset) else {
            return Ok(IndexEntry {
                compressed: 0,
                uncompressed: 0,
                stream: None,
            });
        };
        let OffsetPair {
            compressed: c,
            uncompressed: u,
        } = self.offsets[n];
        let mut stream = None;
        if self.list_streams && !self.lenient(c) {
            // At the start of a joined index, the entry is its implicit one, which needs no
            // listed stream.
            match self.stream_at(c) {
                Some(k) if self.streams[k].offset == c || !self.link_start(c) => {
                    stream = Some(&self.streams[k]);
                }
                _ if !self.link_start(c) => {
                    return Err(Error::Invalid("entry without a listed stream").into());
                }
                _ => {}
            }
        }
        Ok(IndexEntry {
            compressed: c,
            uncompressed: u,
            stream,
        })
    }

    /// The number of the listed stream with the largest offset at or below the compressed
    /// offset `c`, which is the stream of an entry at `c`.
    pub(crate) fn stream_at(&self, c: u64) -> Option<usize> {
        self.streams
            .partition_point(|s| s.offset <= c)
            .checked_sub(1)
    }

    /// Whether the compressed offset `c` is in the data of a joined index that lists no streams.
    pub(crate) fn lenient(&self, c: u64) -> bool {
        let n = self.links.partition_point(|l| l.c <= c);
        n > 0 && self.links[n - 1].lenient
    }

    /// Whether the data of a joined index starts at the compressed offset `c`. An entry there is
    /// the implicit entry 0, 0 of that index, which needs no listed stream (`SPEC_DICT.md` 3.4).
    pub(crate) fn link_start(&self, c: u64) -> bool {
        self.links.binary_search_by_key(&c, |l| l.c).is_ok()
    }

    /// Reduce entry count to ≤ 65 535 by dropping entries while widening
    /// the implicit block size.  Matches Go `Index.reduce`.
    fn reduce(&mut self) {
        if self.offsets.len() < MAX_INDEX_ENTRIES {
            return;
        }
        let mut remove_n = (self.offsets.len() + 1) / MAX_INDEX_ENTRIES;
        while self.est_block_uncomp * (remove_n as u64 + 1) < MIN_INDEX_DIST
            && self.offsets.len() / (remove_n + 1) > 1000
        {
            remove_n += 1;
        }
        let mut j = 0usize;
        let mut idx = 0usize;
        while idx < self.offsets.len() {
            self.offsets[j] = self.offsets[idx];
            j += 1;
            idx += 1 + remove_n;
        }
        self.offsets.truncate(j);
        self.est_block_uncomp += self.est_block_uncomp * remove_n as u64;
    }

    /// Halve the in-memory footprint by doubling `est_block_uncomp` and
    /// dropping entries that fall within the new spacing.  Matches Go
    /// `Index.reduceLight`.
    fn reduce_light(&mut self) {
        self.est_block_uncomp *= 2;
        let mut j = 0usize;
        let mut idx = 0usize;
        while idx < self.offsets.len() {
            let base = self.offsets[idx];
            self.offsets[j] = base;
            j += 1;
            idx += 1;
            while idx < self.offsets.len()
                && self.offsets[idx].uncompressed - base.uncompressed < self.est_block_uncomp
            {
                idx += 1;
            }
        }
        self.offsets.truncate(j);
    }

    /// Encode this index into `buf` as a self-contained 0x40 chunk, or a 0x41 chunk if it lists
    /// streams. The chunk includes header, trailer, and chunk-length prefix — the
    /// output can be concatenated to a closed MinLZ stream.
    ///
    /// `total_uncomp` / `total_comp` are recorded in the index (and on the
    /// wire as `-1` when `None`, e.g. a padded compressed total).
    ///
    /// Matches Go `Index.appendTo`.
    ///
    /// # Errors
    /// [`io::ErrorKind::InvalidData`] if either total exceeds `i64::MAX`; the signed wire
    /// format cannot represent it. (Stored offsets are already bounded by
    /// [`add`](Self::add).) Also if the index lists streams and an entry has none to store with
    /// it: entries [`add`](Self::add)ed before the first listed stream or into the start of one,
    /// and entries that [`load_stream`](Self::load_stream) joined from an index that lists no
    /// streams, or where a joined index starts without a listed stream. And if it lists more than
    /// the 131,072 streams that chunk 0x41 holds, as a join may. [`index_stream`] indexes such
    /// files.
    pub fn append_to(
        &mut self,
        buf: &mut Vec<u8>,
        total_uncomp: Option<u64>,
        total_comp: Option<u64>,
    ) -> io::Result<()> {
        for t in [total_uncomp, total_comp].into_iter().flatten() {
            if t > i64::MAX as u64 {
                return Err(Error::Invalid("index total exceeds i64 wire range").into());
            }
        }
        self.reduce();
        // Chunk 0x41 gives each entry the listed stream at or before it, and stores no joins.
        let stored = |c: u64| {
            !self.lenient(c)
                && self.stream_at(c).is_some_and(|k| {
                    let s = &self.streams[k];
                    c == s.offset || !self.link_start(c) && c - s.offset >= s.start_len()
                })
        };
        if self.list_streams && !self.offsets.iter().all(|o| stored(o.compressed)) {
            return Err(Error::Invalid("entry without its stream in chunk 0x41").into());
        }
        if self.list_streams && self.streams.len() > MAX_INDEX_STREAMS {
            return Err(Error::Invalid("more streams than chunk 0x41 holds").into());
        }
        self.total_uncompressed = total_uncomp;
        self.total_compressed = total_comp;
        let (chunk_type, header, trailer) = if self.list_streams {
            (CHUNK_TYPE_INDEX_DICT, INDEX_DICT_HEADER, INDEX_DICT_TRAILER)
        } else {
            (CHUNK_TYPE_INDEX, INDEX_HEADER, INDEX_TRAILER)
        };
        let init = buf.len();
        buf.extend_from_slice(&[chunk_type, 0, 0, 0]);
        buf.extend_from_slice(header);
        put_varint(buf, opt_to_wire(total_uncomp));
        put_varint(buf, opt_to_wire(total_comp));
        put_varint(buf, self.est_block_uncomp as i64);
        put_varint(buf, self.offsets.len() as i64);

        let est = self.est_block_uncomp;
        let mut has_uncomp: u8 = 0;
        for (idx, info) in self.offsets.iter().enumerate() {
            if idx == 0 {
                if info.uncompressed != 0 {
                    has_uncomp = 1;
                    break;
                }
                continue;
            }
            let prev = self.offsets[idx - 1].uncompressed;
            if info.uncompressed != prev + est {
                has_uncomp = 1;
                break;
            }
        }
        buf.push(has_uncomp);

        if has_uncomp == 1 {
            for (idx, info) in self.offsets.iter().enumerate() {
                let mut u = info.uncompressed as i64;
                if idx > 0 {
                    let prev = self.offsets[idx - 1].uncompressed as i64;
                    u -= prev + est as i64;
                }
                put_varint(buf, u);
            }
        }

        let mut c_predict = (est / 2) as i64;
        for (idx, info) in self.offsets.iter().enumerate() {
            let mut c = info.compressed as i64;
            if idx > 0 {
                let prev = self.offsets[idx - 1].compressed as i64;
                c -= prev + c_predict;
                c_predict += c / 2;
            }
            put_varint(buf, c);
        }

        // The streams (SPEC_DICT.md 3.4).
        if self.list_streams {
            put_varint(buf, self.streams.len() as i64);
            for s in &self.streams {
                put_varint(buf, s.offset as i64);
                buf.extend_from_slice(s.identifier());
                if s.has_dict {
                    buf.extend_from_slice(&s.dict_id.to_le_bytes());
                    put_varint(buf, s.dict_size.into());
                }
            }
        }

        let size = (buf.len() - init + 4 + trailer.len()) as u32;
        buf.extend_from_slice(&size.to_le_bytes());
        buf.extend_from_slice(trailer);

        let chunk_len = (buf.len() - init - SKIPPABLE_FRAME_HEADER) as u32;
        buf[init + 1] = chunk_len as u8;
        buf[init + 2] = (chunk_len >> 8) as u8;
        buf[init + 3] = (chunk_len >> 16) as u8;
        Ok(())
    }

    /// Decode an index from `bytes`: a 0x40 chunk, a 0x41 chunk that lists streams, or the
    /// legacy 0x99 chunk; matches Go `Index.Load`. A 0x41 chunk is checked as `SPEC_DICT.md`
    /// A.3 says for indexes.
    ///
    /// Returns the unconsumed tail (bytes after the chunk).
    pub fn load<'a>(&mut self, bytes: &'a [u8]) -> io::Result<&'a [u8]> {
        Ok(self.load_chunk(bytes)?)
    }

    fn load_chunk<'a>(&mut self, bytes: &'a [u8]) -> Result<&'a [u8]> {
        if bytes.len() <= 4 + INDEX_HEADER.len() + INDEX_TRAILER.len() {
            return Err(Error::Truncated);
        }
        self.links.clear();
        let (header, trailer) = match bytes[0] {
            CHUNK_TYPE_INDEX | LEGACY_INDEX_CHUNK => (INDEX_HEADER, INDEX_TRAILER),
            CHUNK_TYPE_INDEX_DICT => (INDEX_DICT_HEADER, INDEX_DICT_TRAILER),
            _ => return Err(Error::BadFormat("bad chunk type")),
        };
        let chunk_len =
            (bytes[1] as usize) | ((bytes[2] as usize) << 8) | ((bytes[3] as usize) << 16);
        if bytes.len() - 4 < chunk_len {
            return Err(Error::Truncated);
        }
        let (chunk, next) = bytes[4..].split_at(chunk_len);
        let mut b = chunk
            .strip_prefix(header.as_slice())
            .ok_or(Error::BadFormat("bad header"))?;

        let v = chunk_varint(&mut b)?;
        if v < 0 {
            // The uncompressed total is always known in a valid index.
            return Err(Error::Invalid("negative total uncompressed"));
        }
        self.total_uncompressed = Some(v as u64);
        self.total_compressed = wire_to_opt(chunk_varint(&mut b)?);
        let v = chunk_varint(&mut b)?;
        if v < 0 {
            return Err(Error::Invalid("negative est_block"));
        }
        self.est_block_uncomp = v as u64;

        // Each entry takes at least a byte.
        let v = chunk_varint(&mut b)?;
        if v < 0 || v > MAX_INDEX_ENTRIES as i64 || v > b.len() as i64 {
            return Err(Error::Invalid("entry count out of range"));
        }
        let entries = v as usize;

        if entries > self.offsets.capacity() {
            self.offsets = Vec::with_capacity(entries);
        } else {
            self.offsets.clear();
        }
        self.offsets.resize(entries, OffsetPair::default());

        let (&has_uncomp, rest) = b.split_first().ok_or(Error::Truncated)?;
        b = rest;
        if has_uncomp > 1 {
            return Err(Error::BadFormat("invalid has_uncompressed byte"));
        }

        let est = self.est_block_uncomp as i64;
        for idx in 0..entries {
            let mut u_off = 0i64;
            if has_uncomp != 0 {
                u_off = chunk_varint(&mut b)?;
            }
            if idx > 0 {
                let prev = self.offsets[idx - 1].uncompressed as i64;
                u_off = prev
                    .checked_add(est)
                    .and_then(|s| u_off.checked_add(s))
                    .ok_or(Error::Invalid("uncompressed offset overflow"))?;
                if u_off <= prev {
                    return Err(Error::Invalid("non-monotonic uncompressed offset"));
                }
            }
            if u_off < 0 {
                return Err(Error::Invalid("negative uncompressed offset"));
            }
            self.offsets[idx].uncompressed = u_off as u64;
        }

        let mut c_predict = est / 2;
        for idx in 0..entries {
            let mut c_off = chunk_varint(&mut b)?;
            if idx > 0 {
                let predict_next = c_predict
                    .checked_add(c_off / 2)
                    .ok_or(Error::Invalid("compressed predictor overflow"))?;
                let prev = self.offsets[idx - 1].compressed as i64;
                c_off = prev
                    .checked_add(c_predict)
                    .and_then(|s| c_off.checked_add(s))
                    .ok_or(Error::Invalid("compressed offset overflow"))?;
                if c_off <= prev {
                    return Err(Error::Invalid("non-monotonic compressed offset"));
                }
                c_predict = predict_next;
            }
            if c_off < 0 {
                return Err(Error::Invalid("negative compressed offset"));
            }
            self.offsets[idx].compressed = c_off as u64;
        }

        self.streams.clear();
        self.list_streams = header == INDEX_DICT_HEADER;
        if self.list_streams {
            b = self.load_streams(b)?;
        }
        if b.len() < 4 + trailer.len() {
            return Err(Error::Truncated);
        }
        // The block size, the size of the whole chunk, and the trailer end the chunk (SPEC.md 4.12).
        let size = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        if b.len() != 4 + trailer.len() || size != SKIPPABLE_FRAME_HEADER + chunk_len {
            return Err(Error::Invalid("bad block size"));
        }
        if &b[4..] != trailer.as_slice() {
            return Err(Error::Invalid("bad trailer"));
        }
        Ok(next)
    }

    /// Loads the streams that a 0x41 index lists from `b`, and checks them and the entries as
    /// `SPEC_DICT.md` A.3 says. Returns the rest of `b`.
    fn load_streams<'a>(&mut self, mut b: &'a [u8]) -> Result<&'a [u8]> {
        let n = chunk_varint(&mut b)?;
        // Each stream takes at least 2 bytes: its offset and its info byte.
        if n < 0 || n > MAX_INDEX_STREAMS as i64 || n > (b.len() / 2) as i64 {
            return Err(Error::Invalid("bad number of streams"));
        }
        self.streams.reserve(n as usize);
        for _ in 0..n {
            let off = chunk_varint(&mut b)?;
            if off < 0
                || self.streams.last().is_some_and(|s| off as u64 <= s.offset)
                || self.total_compressed.is_some_and(|t| off as u64 >= t)
            {
                return Err(Error::Invalid("bad stream position"));
            }
            // The identifier is the info byte and the extension bytes it announces (SPEC.md 4.1.2).
            let id_len = 1 + b.iter().take_while(|&&x| x & STREAM_FLAG_EXT != 0).count();
            if id_len > b.len() {
                return Err(Error::Invalid("stream identifier cut short"));
            }
            let (id, rest) = b.split_at(id_len);
            let mut s = StreamInfo::new(off as u64, id)?;
            b = rest;
            if s.has_dict {
                let Some((dict_id, mut rest)) = b.split_first_chunk::<DICT_ID_SIZE>() else {
                    return Err(Error::Invalid("dictionary ID cut short"));
                };
                // A 0x21 chunk holds at least the 10 bytes of the smallest dictionary.
                let size = chunk_varint(&mut rest)?;
                let sizes = (CHUNK_HEADER_SIZE + DICT_ID_SIZE + 2) as i64
                    ..=(CHUNK_HEADER_SIZE + MAX_USER_CHUNK_SIZE) as i64;
                if size != 0 && !sizes.contains(&size) {
                    return Err(Error::Invalid("bad dictionary chunk size"));
                }
                s.set_dict(u64::from_le_bytes(*dict_id), size as usize);
                b = rest;
            }
            self.streams.push(s);
        }
        if self
            .streams
            .windows(2)
            .any(|w| w[1].offset - w[0].offset < w[0].start_len())
        {
            return Err(Error::Invalid("stream start past the next stream"));
        }
        // Each entry is in a listed stream, after its dictionary chunk or at its identifier.
        for e in &self.offsets {
            let Some(k) = self.stream_at(e.compressed) else {
                return Err(Error::Invalid("entry before the first listed stream"));
            };
            let s = &self.streams[k];
            if e.compressed != s.offset && e.compressed - s.offset < s.start_len() {
                return Err(Error::Invalid("entry in the start of its stream"));
            }
        }
        Ok(b)
    }

    /// Load the index at the end of `rs`, by its trailer, as Go `Index.LoadStream` does.
    ///
    /// An index covers the data from its compressed offset 0 up to it (`SPEC.md` 4.12.1). Where
    /// that starts after the start of `rs`, as for the last of concatenated streams with indexes,
    /// `load_stream` follows the indexes before it back to the start of `rs`, and joins them into
    /// one, whose offsets count from the start of `rs`. If the data before such a start has no
    /// index of its own, or one without a compressed size, it returns an error: [`index_stream`]
    /// indexes all of `rs`. The index is unchanged on errors.
    ///
    /// # Errors
    /// [`io::ErrorKind::Unsupported`] if `rs` doesn't end with an index, or the data before an
    /// index has none to join; [`io::ErrorKind::InvalidData`] for corrupt indexes;
    /// [`io::ErrorKind::UnexpectedEof`] for an index longer than `rs`; I/O errors as they are.
    pub fn load_stream<R: Read + Seek>(&mut self, rs: &mut R) -> io::Result<()> {
        let size = rs.seek(SeekFrom::End(0))?;
        let mut last = Index::default();
        let end = last.load_end(rs, size)?;
        let base = match last.total_compressed {
            Some(t) if t < end => end - t,
            _ => {
                *self = last;
                return Ok(());
            }
        };
        // Without a stream there, the offsets count from the start of rs, as those of an index
        // stored elsewhere.
        if !stream_start_at(rs, base)? {
            *self = last;
            return Ok(());
        }
        let (mut entries, mut streams) = (last.offsets.len(), last.streams.len());
        let mut links = vec![(last, base)];
        let mut base = base;
        while base > 0 {
            let mut p = Index::default();
            let at = match p.load_end(rs, base) {
                Err(e) if e.kind() == io::ErrorKind::Unsupported => {
                    return Err(
                        Error::BadFormat("the streams before an index have no index").into(),
                    );
                }
                r => r?,
            };
            let Some(t) = p.total_compressed else {
                return Err(Error::BadFormat(
                    "the index of the streams before an index has no compressed size",
                )
                .into());
            };
            // Memory: 16 bytes for each entry and 56 for each listed stream, and the file has 2 or
            // more bytes for each. Streams without entries can be listed, so they count apart.
            entries += p.offsets.len();
            streams += p.streams.len();
            if links.len() >= MAX_INDEX_STREAMS
                || entries > 16 * MAX_INDEX_ENTRIES
                || streams > 16 * MAX_INDEX_ENTRIES
            {
                return Err(Error::Invalid("too many indexes to join").into());
            }
            base = at
                .checked_sub(t)
                .ok_or(Error::Invalid("index data before the start"))?;
            if !stream_start_at(rs, base)? {
                return Err(Error::Invalid("no stream at the start of index data").into());
            }
            links.push((p, base));
        }
        links.reverse();
        *self = join(&links, end, entries)?;
        Ok(())
    }

    /// Loads the index that ends at offset `end` of `rs`, and returns the offset of its chunk.
    fn load_end<R: Read + Seek>(&mut self, rs: &mut R, end: u64) -> io::Result<u64> {
        if end < 10 {
            return Err(Error::BadFormat("trailer not found").into());
        }
        rs.seek(SeekFrom::Start(end - 10))?;
        let mut tail = [0u8; 10];
        rs.read_exact(&mut tail)?;
        if &tail[4..] != INDEX_TRAILER.as_slice() && &tail[4..] != INDEX_DICT_TRAILER.as_slice() {
            return Err(Error::BadFormat("trailer not found").into());
        }
        let sz = u64::from(u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]));
        if sz > (MAX_USER_CHUNK_SIZE + SKIPPABLE_FRAME_HEADER) as u64 {
            return Err(Error::Invalid("size exceeds maximum").into());
        }
        if sz > end {
            return Err(Error::Truncated.into());
        }
        rs.seek(SeekFrom::Start(end - sz))?;
        let mut buf = vec![0u8; sz as usize];
        rs.read_exact(&mut buf)?;
        if !self.load_chunk(&buf)?.is_empty() {
            return Err(Error::Invalid("index chunk shorter than its size").into());
        }
        Ok(end - sz)
    }

    /// Render this index as JSON.  Matches Go `Index.JSON`'s field order
    /// (`encoding/json` defaults with two-space indent); unknown totals
    /// render as `-1` to match the Go output.
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(64 + self.offsets.len() * 64);
        s.push_str("{\n");
        s.push_str(&format!(
            "  \"total_uncompressed\": {},\n",
            opt_to_wire(self.total_uncompressed)
        ));
        s.push_str(&format!(
            "  \"total_compressed\": {},\n",
            opt_to_wire(self.total_compressed)
        ));
        if self.offsets.is_empty() {
            s.push_str("  \"offsets\": null,\n");
        } else {
            s.push_str("  \"offsets\": [\n");
            for (i, o) in self.offsets.iter().enumerate() {
                s.push_str("    {\n");
                s.push_str(&format!("      \"compressed\": {},\n", o.compressed));
                s.push_str(&format!("      \"uncompressed\": {}\n", o.uncompressed));
                s.push_str(if i + 1 == self.offsets.len() {
                    "    }\n"
                } else {
                    "    },\n"
                });
            }
            s.push_str("  ],\n");
        }
        if !self.streams.is_empty() {
            s.push_str("  \"streams\": [\n");
            for (i, st) in self.streams.iter().enumerate() {
                let mut fields = vec![
                    format!("\"offset\": {}", st.offset),
                    format!("\"max_block_size\": {}", st.max_block_size),
                ];
                if st.simd {
                    fields.push("\"simd\": true".into());
                }
                if let Some(id) = st.dict_id() {
                    fields.push(format!("\"dict_id\": \"{}\"", IdDisplay(id)));
                }
                if let Some(n) = st.dict_chunk_size() {
                    fields.push(format!("\"dict_size\": {n}"));
                }
                s.push_str("    {\n      ");
                s.push_str(&fields.join(",\n      "));
                s.push_str(if i + 1 == self.streams.len() {
                    "\n    }\n"
                } else {
                    "\n    },\n"
                });
            }
            s.push_str("  ],\n");
        }
        s.push_str(&format!(
            "  \"est_block_uncompressed\": {}\n",
            self.est_block_uncomp
        ));
        s.push('}');
        s
    }

    /// Makes the index list the streams of its entries after reduction, which `held` has, in
    /// offset order. Entries in streams that have no identifier to list, S2 and Snappy streams,
    /// are dropped (Go `Index.listHeld`).
    fn list_held(&mut self, mut held: Vec<StreamInfo>) {
        self.reduce();
        entry_streams(&mut held, &self.offsets);
        let mut k = 0;
        self.offsets.retain(|e| {
            while k + 1 < held.len() && held[k + 1].offset <= e.compressed {
                k += 1;
            }
            held[k].id_len > 0
        });
        held.retain(|s| s.id_len > 0);
        self.streams = held;
        self.list_streams = true;
    }

    /// Adds an entry to an index that `load_stream` joins. The entry of the next block at the
    /// same uncompressed offset decodes less, so it replaces the one before.
    fn push_joined(&mut self, compressed: u64, uncompressed: u64) {
        if self
            .offsets
            .last()
            .is_some_and(|l| l.uncompressed == uncompressed)
        {
            self.offsets.pop();
        }
        self.offsets.push(OffsetPair {
            compressed,
            uncompressed,
        });
    }
}

/// Joins the indexes `links`, each with the compressed offset where its data starts, in file
/// order, into one whose data ends at `end`. They have `entries` entries.
fn join(links: &[(Index, u64)], end: u64, entries: usize) -> Result<Index> {
    let listing = links.iter().any(|(ix, _)| ix.list_streams);
    let mut j = Index {
        total_compressed: Some(end),
        est_block_uncomp: links.last().map_or(0, |(ix, _)| ix.est_block_uncomp),
        list_streams: listing,
        offsets: Vec::with_capacity(entries + links.len()),
        ..Index::default()
    };
    let mut u = 0u64;
    for (k, (ix, c)) in links.iter().enumerate() {
        // The implicit entry 0, 0 of each index, at the start of its data.
        if k > 0 {
            j.push_joined(*c, u);
        }
        // Loaded indexes have both totals; load_stream joins only those with a compressed size.
        let (Some(tc), Some(tu)) = (ix.total_compressed, ix.total_uncompressed) else {
            unreachable!("joined index without its sizes");
        };
        for o in &ix.offsets {
            if o.compressed >= tc || o.uncompressed > tu {
                return Err(Error::Invalid("entry past the data of its index"));
            }
            j.push_joined(c + o.compressed, u + o.uncompressed);
        }
        j.streams.extend(ix.streams.iter().map(|s| StreamInfo {
            offset: s.offset + c,
            ..*s
        }));
        if listing {
            j.links.push(IndexLink {
                c: *c,
                lenient: !ix.list_streams,
            });
        }
        u = u
            .checked_add(tu)
            .filter(|&v| v <= i64::MAX as u64)
            .ok_or(Error::Invalid("joined size overflows"))?;
    }
    j.total_uncompressed = Some(u);
    Ok(j)
}

/// Whether a MinLZ, S2 or Snappy stream identifier, or the EOF chunk of an empty stream, starts
/// at offset `off` of `rs` (Go `streamStartAt`).
fn stream_start_at<R: Read + Seek>(rs: &mut R, off: u64) -> io::Result<bool> {
    rs.seek(SeekFrom::Start(off))?;
    let mut b = [0u8; CHUNK_HEADER_SIZE + MAX_VARINT_LEN_64];
    match rs.read_exact(&mut b) {
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
        r => r?,
    }
    // A stream may be only its EOF chunk, whose size is then 0 if it has one (SPEC.md 4.6).
    let n = (b[1] as usize) | ((b[2] as usize) << 8) | ((b[3] as usize) << 16);
    if b[0] == CHUNK_TYPE_EOF && n <= MAX_VARINT_LEN_64 {
        let size = &b[CHUNK_HEADER_SIZE..CHUNK_HEADER_SIZE + n];
        return Ok(n == 0 || matches!(read_uvarint(size), Ok((0, k)) if k == n));
    }
    let body = &b[CHUNK_HEADER_SIZE..CHUNK_HEADER_SIZE + MAGIC_BODY_LEN];
    Ok(b[0] == CHUNK_TYPE_STREAM_IDENTIFIER
        && (body.starts_with(MAGIC_BODY_MINLZ)
            || body == MAGIC_BODY_S2
            || body == MAGIC_BODY_SNAPPY))
}

/// Keeps the streams of `held` that hold an entry of `offs`. Both are in offset order, and `held`
/// has the stream of each entry (Go `entryStreams`).
fn entry_streams(held: &mut Vec<StreamInfo>, offs: &[OffsetPair]) {
    let (mut out, mut k) = (0, 0);
    if held.is_empty() {
        return;
    }
    for e in offs {
        while k + 1 < held.len() && held[k + 1].offset <= e.compressed {
            k += 1;
        }
        // Each kept stream comes from a later k, so out <= k.
        if out == 0 || held[out - 1].offset != held[k].offset {
            held[out] = held[k];
            out += 1;
        }
    }
    held.truncate(out);
}

/// Walk a MinLZ stream end-to-end and build an index from the chunk
/// headers without decoding any block payload.  The returned bytes are
/// the encoded index chunk (ready to be appended to the stream or stored
/// separately).
///
/// The stream structure is checked, as far as it shows without decoding blocks: the stream
/// identifiers, the block sizes they allow, the dictionary chunks (`SPEC_DICT.md` 3.2, whose
/// dictionaries must be valid when embedded), and the EOF chunks. If a stream has a dictionary,
/// the index lists the stream of each entry, in a 0x41 chunk (`SPEC_DICT.md` 3.4). It then has no
/// entries in S2 and Snappy streams, which it can't list.
///
/// It takes no user chunk callbacks, so it fails at non-skippable chunks, reserved (`0x00..=0x3f`)
/// or user (`0xc0..=0xfd`): with [`io::ErrorKind::Unsupported`] in a stream, and with
/// [`io::ErrorKind::InvalidData`] outside one, where they are corrupt (`SPEC.md` 4.6).
///
/// Matches Go `IndexStream`.
///
/// # Example
///
/// Add random access to a stream written without an index. The index is built once and stored
/// beside the stream, which stays unchanged:
///
/// ```
/// use std::io::{Cursor, Write};
///
/// use minlz::index_stream;
/// use minlz::stream::{ReadSeeker, Reader, WriterBuilder};
///
/// let text: String = (0..100_000).map(|i| format!("line {i:07}\n")).collect();
/// let mut w = WriterBuilder::new().block_size(64 << 10).build(Vec::new())?;
/// w.write_all(text.as_bytes())?;
/// let stream = w.finish()?;
///
/// let index = index_stream(&stream[..])?;
///
/// let mut rs = ReadSeeker::with_index(Reader::new(Cursor::new(&stream)), &index)?;
/// let mut line = [0; 13];
/// rs.read_exact_at(&mut line, 70_000 * 13)?;
/// assert_eq!(&line, b"line 0070000\n");
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn index_stream<R: Read>(mut r: R) -> io::Result<Vec<u8>> {
    let mut idx = Index::new();
    let mut comp_pos: u64 = 0;
    let mut uncomp_pos: u64 = 0;

    let mut hdr = [0u8; 4];
    let mut buf = vec![0u8; MAX_USER_CHUNK_SIZE];
    // want_eof is set from a MinLZ stream identifier to its EOF chunk, and ended from an EOF chunk
    // to the next identifier.
    let (mut read_header, mut simd, mut want_dict, mut ended, mut want_eof) =
        (false, false, false, false, false);
    let mut max_block = MAX_BLOCK_SIZE;
    // The output up to the last stream identifier or EOF chunk, after which an EOF chunk counts
    // its size.
    let mut stream_start = 0u64;
    // The stream being read, without an identifier for S2 and Snappy, and the dictionary of its
    // 0x21 chunk: its content size, and whether it has a phrase book.
    let mut cur = StreamInfo::unnamed(0);
    let mut dict: Option<(usize, bool)> = None;
    // The streams that held an entry when it was added, and whether a stream had a dictionary.
    let mut held = Vec::new();
    let mut dicts = false;

    loop {
        match read_exact_or_eof(&mut r, &mut hdr)? {
            ReadOutcome::Eof => {
                // A dictionary chunk must follow an identifier with the flag (SPEC_DICT.md A.3).
                if want_dict {
                    return Err(Error::Invalid("no dictionary chunk after the identifier").into());
                }
                if dicts {
                    idx.list_held(held);
                }
                let mut out = Vec::new();
                idx.append_to(&mut out, Some(uncomp_pos), Some(comp_pos))?;
                return Ok(out);
            }
            ReadOutcome::Ok => {}
        }
        let start_chunk = comp_pos;
        comp_pos += 4;

        let chunk_type = hdr[0];
        if !read_header {
            if chunk_type != CHUNK_TYPE_STREAM_IDENTIFIER && chunk_type != CHUNK_TYPE_EOF {
                return Err(Error::Invalid("missing stream identifier").into());
            }
            read_header = true;
        }
        // A dictionary chunk directly follows a stream identifier with the dictionary flag
        // (SPEC_DICT.md 3.2). A sidecar has a 0x47 chunk there instead, which only 0x44 chunks may
        // come before (SPEC_DICT.md 3.5, A.3).
        let sidecar = want_dict
            && (chunk_type == CHUNK_TYPE_SEARCH_INFO || chunk_type == CHUNK_TYPE_REMOTE_BLOCK_REF);
        let dict_chunk = chunk_type == CHUNK_TYPE_DICT || chunk_type == CHUNK_TYPE_DICT_ID;
        if !sidecar && (dict_chunk != want_dict || want_dict && ended) {
            return Err(Error::Invalid("dictionary chunk out of place").into());
        }
        let chunk_len = (hdr[1] as usize) | ((hdr[2] as usize) << 8) | ((hdr[3] as usize) << 16);
        comp_pos += chunk_len as u64;

        let body = &mut buf[..chunk_len];
        r.read_exact(body).map_err(|_| Error::Truncated)?;

        if sidecar {
            // A sidecar holds no blocks: up to the next identifier, they are corrupt as after an
            // EOF chunk.
            ended = true;
            if chunk_type == CHUNK_TYPE_REMOTE_BLOCK_REF {
                if !dict_ref_ok(body, max_block) {
                    return Err(Error::Invalid("bad dictionary reference of a sidecar").into());
                }
                want_dict = false;
            }
            continue;
        }

        match chunk_type {
            CHUNK_TYPE_LEGACY_COMPRESSED_DATA
            | CHUNK_TYPE_MINLZ_COMPRESSED_DATA
            | CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC
            | CHUNK_TYPE_MINLZ_SIMD => {
                // No block follows an EOF chunk before the next stream identifier (SPEC.md 4.6).
                if chunk_len < CHECKSUM_SIZE || ended {
                    return Err(Error::Invalid("data chunk shorter than CRC or after EOF").into());
                }
                let block = &body[CHECKSUM_SIZE..];
                let (d_len, typ) = match chunk_type {
                    CHUNK_TYPE_MINLZ_SIMD => {
                        if !simd {
                            return Err(Error::Invalid("SIMD chunk without the stream flag").into());
                        }
                        simd_chunk_block(body, max_block)?
                    }
                    // A Snappy/S2 block may be larger than its decoded size, so
                    // only MinLZ chunks get the chunk-body checks.
                    CHUNK_TYPE_LEGACY_COMPRESSED_DATA => (
                        read_uvarint(block)
                            .ok()
                            .and_then(|(v, _)| usize::try_from(v).ok())
                            .ok_or(Error::Invalid("bad block size header"))?,
                        0,
                    ),
                    _ => {
                        let (d_len, hdr_len, typ) = minlz_chunk_header(block)?;
                        // Unlike legacy and uncompressed chunks, MinLZ chunks can't be empty,
                        // nor hold blocks larger than their output (SPEC.md 4.4, 4.5).
                        if d_len == 0 || d_len < block.len() - hdr_len {
                            return Err(Error::Invalid("bad MinLZ chunk size").into());
                        }
                        if d_len > max_block {
                            return Err(Error::Invalid("block exceeds the max block size").into());
                        }
                        (d_len, typ)
                    }
                };
                if d_len > MAX_BLOCK_SIZE {
                    return Err(Error::Invalid("block exceeds max size").into());
                }
                // Blocks of types 2-5 need the dictionary of the stream, and fit it in the block
                // size when it is known.
                if typ >= SIMD_DICT_BLOCK_TYPE {
                    if !cur.has_dict
                        || dict
                            .is_some_and(|(_, phrases)| typ >= SIMD_PHRASE_BLOCK_TYPE && !phrases)
                    {
                        return Err(Error::Invalid("block needs a dictionary").into());
                    }
                    if dict.is_some_and(|(content, _)| content + d_len > max_block) {
                        return Err(Error::Invalid(
                            "dictionary and block exceed the max block size",
                        )
                        .into());
                    }
                }
                // An empty chunk would add an entry at the same offset, and
                // while est_block_uncomp is 0 nothing thins those out.
                if d_len == 0 {
                    continue;
                }
                if idx.est_block_uncomp == 0 {
                    idx.est_block_uncomp = d_len as u64;
                }
                add_held(&mut idx, &mut held, &cur, start_chunk, uncomp_pos)?;
                uncomp_pos += d_len as u64;
            }
            CHUNK_TYPE_UNCOMPRESSED_DATA => {
                if chunk_len < CHECKSUM_SIZE || ended {
                    return Err(
                        Error::Invalid("uncompressed chunk shorter than CRC or after EOF").into(),
                    );
                }
                let n2 = chunk_len - CHECKSUM_SIZE;
                if n2 > max_block {
                    return Err(
                        Error::Invalid("uncompressed block exceeds the max block size").into(),
                    );
                }
                if n2 == 0 {
                    continue;
                }
                if idx.est_block_uncomp == 0 {
                    idx.est_block_uncomp = n2 as u64;
                }
                add_held(&mut idx, &mut held, &cur, start_chunk, uncomp_pos)?;
                uncomp_pos += n2 as u64;
            }
            CHUNK_TYPE_STREAM_IDENTIFIER => {
                // A MinLZ stream ends with its EOF chunk before the next stream, as readers
                // require (SPEC.md 4.6).
                if want_eof {
                    return Err(Error::Invalid("stream without its EOF chunk").into());
                }
                // A longer identifier may come from a later version, so it is unsupported
                // rather than invalid.
                if !(MAGIC_BODY_LEN..=MAX_STREAM_ID_LEN).contains(&chunk_len) {
                    return Err(identifier_len_error(chunk_len).into());
                }
                (max_block, simd, dict, ended) = (MAX_BLOCK_SIZE, false, None, false);
                (cur, stream_start) = (StreamInfo::unnamed(start_chunk), uncomp_pos);
                if !body.starts_with(MAGIC_BODY_MINLZ) {
                    if chunk_len != MAGIC_BODY_LEN {
                        return Err(identifier_len_error(chunk_len).into());
                    }
                    if body != MAGIC_BODY_S2 && body != MAGIC_BODY_SNAPPY {
                        return Err(Error::BadFormat("unknown stream magic").into());
                    }
                    continue;
                }
                cur = StreamInfo::new(start_chunk, &body[MAGIC_BODY_MINLZ.len()..])?;
                (max_block, simd, want_dict, want_eof) =
                    (cur.max_block_size, cur.simd, cur.has_dict, true);
            }
            CHUNK_TYPE_DICT | CHUNK_TYPE_DICT_ID => {
                (want_dict, dicts) = (false, true);
                let Some(id) = body.first_chunk::<DICT_ID_SIZE>() else {
                    return Err(Error::Invalid("dictionary chunk shorter than an ID").into());
                };
                if chunk_type == CHUNK_TYPE_DICT_ID {
                    if chunk_len != DICT_ID_SIZE {
                        return Err(Error::Invalid("bad dictionary ID chunk").into());
                    }
                    // The dictionary comes from the application, so its blocks are only
                    // checked when decoded.
                    cur.set_dict(u64::from_le_bytes(*id), 0);
                    continue;
                }
                cur.set_dict(u64::from_le_bytes(*id), CHUNK_HEADER_SIZE + chunk_len);
                let d = Dict::parse(body).map_err(|e| match e {
                    crate::Error::Unsupported => Error::BadFormat("dictionary of a later version"),
                    _ => Error::Invalid("invalid dictionary"),
                })?;
                dict = Some((d.content_size(), d.phrases().is_some()));
            }
            CHUNK_TYPE_EOF => {
                // The size it may hold is that of the output since the identifier, or 0 after an
                // EOF chunk (SPEC.md 4.6).
                if chunk_len > 0
                    && read_uvarint(body).ok() != Some((uncomp_pos - stream_start, chunk_len))
                {
                    return Err(Error::Invalid("EOF chunk with another size").into());
                }
                (dict, ended, want_eof, stream_start) = (None, true, false, uncomp_pos);
            }
            // No callback reads user chunks here, so non-skippable chunks are unsupported, and
            // corrupt outside a stream (SPEC.md 4.6).
            t if non_skippable(t) => {
                return Err(if ended {
                    Error::Invalid("non-skippable chunk outside a stream")
                } else {
                    Error::BadFormat("non-skippable chunk")
                }
                .into());
            }
            _ => {} // skippable chunks and padding
        }
    }
}

/// Adds the entry at `c`, `u` to `idx` for [`index_stream`], and the stream `cur` to `held` if the
/// entry is in a stream after those of the entries before.
fn add_held(
    idx: &mut Index,
    held: &mut Vec<StreamInfo>,
    cur: &StreamInfo,
    c: u64,
    u: u64,
) -> io::Result<()> {
    idx.add(c, u)?;
    if idx.offsets.last().is_some_and(|e| e.compressed == c)
        && held.last().is_none_or(|h| h.offset != cur.offset)
    {
        held.push(*cur);
        if held.len() > 2 * MAX_INDEX_STREAMS {
            entry_streams(held, &idx.offsets);
        }
    }
    Ok(())
}

/// The error for a stream identifier chunk of `n` bytes, which readers don't read. A longer one
/// may come from a later version, so it is unsupported rather than invalid.
fn identifier_len_error(n: usize) -> Error {
    if n > MAGIC_BODY_LEN {
        Error::BadFormat("stream identifier of a later version")
    } else {
        Error::Invalid("bad stream identifier length")
    }
}

/// The decoded size, the header length and the type of the block of a MinLZ chunk (0x02, 0x03),
/// whose chunk type allows only types 0, 3 and 5 (Go `minLZChunkHeader`).
fn minlz_chunk_header(block: &[u8]) -> Result<(usize, usize, u8)> {
    let bad = Error::Invalid("bad block size header");
    let (v, n) = read_uvarint(block).map_err(|_| bad)?;
    let typ = v >> 24;
    if typ != 0 && typ != MINLZ_DICT_BLOCK_TYPE.into() && typ != MINLZ_PHRASE_BLOCK_TYPE.into() {
        return Err(bad);
    }
    Ok(((v & ((1 << 24) - 1)) as usize, n, typ as u8))
}

/// The decoded size and the type of the block of a SIMD chunk, whose chunk type allows only types
/// 1, 2 and 4, in a stream with the maximum block size `max_block` (Go `simdChunkBlock` and
/// `simdHeaderOf`).
fn simd_chunk_block(payload: &[u8], max_block: usize) -> Result<(usize, u8)> {
    let bad = Error::Invalid("bad SIMD block header");
    let src = payload.get(SIMD_HASH_SIZE..).ok_or(bad)?;
    let (size, typ, _) = simd::simd_header_of(src, true).map_err(|_| bad)?;
    if size > max_block {
        return Err(Error::Invalid("block exceeds the max block size"));
    }
    Ok((size, typ))
}

/// Whether the 0x47 chunk data `b` starts with a reference to a dictionary chunk in a stream with
/// the maximum block size `max_block`: two varints, the second of them `max_block` (Go `dictRefOK`).
fn dict_ref_ok(b: &[u8], max_block: usize) -> bool {
    let Ok((_, k)) = read_uvarint(b) else {
        return false;
    };
    matches!(read_uvarint(&b[k..]), Ok((size, _)) if size == max_block as u64)
}

/// Strip the chunk envelope from an encoded index (0x40 or 0x41), leaving only the
/// payload.  Returns `None` on malformed input.
///
/// Matches Go `RemoveIndexHeaders`.
pub fn remove_index_headers(b: &[u8]) -> Option<&[u8]> {
    let save = 4 + INDEX_HEADER.len() + INDEX_TRAILER.len() + 4;
    if b.len() <= save {
        return None;
    }
    let (header, trailer) = match b[0] {
        CHUNK_TYPE_INDEX => (INDEX_HEADER, INDEX_TRAILER),
        CHUNK_TYPE_INDEX_DICT => (INDEX_DICT_HEADER, INDEX_DICT_TRAILER),
        _ => return None,
    };
    let chunk_len = (b[1] as usize) | ((b[2] as usize) << 8) | ((b[3] as usize) << 16);
    let b = &b[4..];
    if b.len() < chunk_len {
        return None;
    }
    let b = &b[..chunk_len];
    // chunk_len may be shorter than the header.
    let b = b.strip_prefix(header.as_slice())?;
    let b = b.strip_suffix(trailer.as_slice())?;
    if b.len() < 4 {
        return None;
    }
    Some(&b[..b.len() - 4])
}

/// Re-wrap a payload produced by [`remove_index_headers`] back into a
/// valid index chunk.  Matches Go `RestoreIndexHeaders`: an index that lists streams (0x41) is
/// told from others (0x40) by the fields after those of every index.
pub fn restore_index_headers(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }
    let (chunk_type, header, trailer) = match index_fields_len(input) {
        Some(n) if n < input.len() => {
            (CHUNK_TYPE_INDEX_DICT, INDEX_DICT_HEADER, INDEX_DICT_TRAILER)
        }
        _ => (CHUNK_TYPE_INDEX, INDEX_HEADER, INDEX_TRAILER),
    };
    let mut b = Vec::with_capacity(4 + header.len() + input.len() + trailer.len() + 4);
    b.extend_from_slice(&[chunk_type, 0, 0, 0]);
    b.extend_from_slice(header);
    b.extend_from_slice(input);
    let size = (b.len() + 4 + trailer.len()) as u32;
    b.extend_from_slice(&size.to_le_bytes());
    b.extend_from_slice(trailer);
    let chunk_len = (b.len() - SKIPPABLE_FRAME_HEADER) as u32;
    b[1] = chunk_len as u8;
    b[2] = (chunk_len >> 8) as u8;
    b[3] = (chunk_len >> 16) as u8;
    b
}

/// The length of the fields that every index has (`SPEC.md` 4.12) at the start of `b`, if they
/// parse (Go `indexFieldsLen`).
fn index_fields_len(mut b: &[u8]) -> Option<usize> {
    let len = b.len();
    // The totals and the block size estimate, then the number of entries.
    for _ in 0..3 {
        chunk_varint(&mut b).ok()?;
    }
    let entries = chunk_varint(&mut b).ok()?;
    let (&has_uncomp, rest) = b.split_first()?;
    if entries < 0 || entries > MAX_INDEX_ENTRIES as i64 || has_uncomp > 1 {
        return None;
    }
    b = rest;
    for _ in 0..entries * (1 + i64::from(has_uncomp)) {
        chunk_varint(&mut b).ok()?;
    }
    Some(len - b.len())
}

// -------- internal helpers --------

/// Map an optional byte count to its wire encoding (`-1` == unknown).
///
/// The `Some` value must be `<= i64::MAX`; callers guarantee this by
/// bounding offsets in [`Index::add`] and totals in [`Index::append_to`],
/// and `load`/`load_stream` only ever store values decoded from `i64`.
fn opt_to_wire(v: Option<u64>) -> i64 {
    debug_assert!(v.is_none_or(|x| x <= i64::MAX as u64));
    v.map_or(-1, |x| x as i64)
}

/// Inverse of [`opt_to_wire`]: a negative wire value means "unknown".
fn wire_to_opt(v: i64) -> Option<u64> {
    if v < 0 { None } else { Some(v as u64) }
}

enum ReadOutcome {
    Ok,
    Eof,
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> io::Result<ReadOutcome> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..]) {
            Ok(0) => {
                if n == 0 {
                    return Ok(ReadOutcome::Eof);
                }
                return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
            }
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(ReadOutcome::Ok)
}

fn put_uvarint(buf: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        buf.push((v as u8) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

fn put_varint(buf: &mut Vec<u8>, v: i64) {
    let zz = ((v as u64) << 1) ^ ((v >> 63) as u64);
    put_uvarint(buf, zz)
}

fn read_uvarint(b: &[u8]) -> Result<(u64, usize)> {
    let mut x = 0u64;
    let mut s = 0u32;
    for (i, &byte) in b.iter().enumerate() {
        if i == MAX_VARINT_LEN_64 {
            return Err(Error::Invalid("varint overflow"));
        }
        if byte < 0x80 {
            if i == MAX_VARINT_LEN_64 - 1 && byte > 1 {
                return Err(Error::Invalid("varint overflow"));
            }
            return Ok((x | (u64::from(byte) << s), i + 1));
        }
        x |= u64::from(byte & 0x7f) << s;
        s += 7;
    }
    Err(Error::Truncated) // ran out of bytes before the varint terminated
}

fn read_varint(b: &[u8]) -> Result<(i64, usize)> {
    let (u, n) = read_uvarint(b)?;
    let v = ((u >> 1) as i64) ^ -((u & 1) as i64);
    Ok((v, n))
}

/// Reads a varint of an index chunk from `b`, and advances past it. The chunk is complete, so a
/// varint that runs out is corrupt, as in Go.
fn chunk_varint(b: &mut &[u8]) -> Result<i64> {
    let (v, n) = read_varint(b).map_err(|_| Error::Invalid("bad varint"))?;
    *b = &b[n..];
    Ok(v)
}

#[cfg(test)]
mod stream_tests;
#[cfg(test)]
mod tests;
