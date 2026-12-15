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

//! Random-access reader: `ReadSeeker<R>` for `R: Read + Seek`, and readers that start at index
//! entries ([`ReaderBuilder::build_at`]).
//!
//! Mirrors Go `reader.go:ReadSeeker` and `Index.NewReader`.  Uses the
//! [`Index`](crate::index::Index) to translate uncompressed offsets into compressed file offsets,
//! then drives the existing [`Reader`] over the seeked position.  An index that lists streams
//! (chunk 0x41, `SPEC_DICT.md` 3.4) makes a start read and check the identifier and the
//! dictionary chunk of the entry's stream first.

use std::io::{self, Read, Seek, SeekFrom};
use std::sync::Arc;

use crate::dict::{self, Dict};
use crate::index::{
    CHUNK_TYPE_INDEX, CHUNK_TYPE_INDEX_DICT, Index, LEGACY_INDEX_CHUNK, StreamInfo,
    restore_index_headers,
};

use super::error::{Error, Result};
use super::format::{
    CHUNK_HEADER_SIZE, CHUNK_TYPE_DICT, CHUNK_TYPE_DICT_ID, CHUNK_TYPE_STREAM_IDENTIFIER,
    MAGIC_BODY, read_chunk_len,
};
use super::reader::{app_err, clone_io_err};
use super::{Reader, ReaderBuilder};

/// Header expected at offset 4 of a fully-framed `0x40` / `0x99` index
/// chunk.  Used by [`looks_like_full_index_chunk`] to disambiguate
/// between the full chunk and the bare form from
/// [`crate::index::remove_index_headers`].
const INDEX_HEADER: &[u8; 6] = b"s2idx\x00";
/// The header of a fully-framed `0x41` index chunk (`SPEC_DICT.md` 3.4).
const INDEX_DICT_HEADER: &[u8; 6] = b"mZIDx\x00";

/// The most dictionaries of 0x21 chunks that a reader keeps for later starts in their streams.
const MAX_SEEK_DICTS: usize = 8;

/// What a reader that starts at index entries knows of the file: the index, the listed streams it
/// has checked, and while it reads on from a start, the streams it reads against those the index
/// lists (Go `indexReads` and `Reader.listed*`).
pub(super) struct Seeking {
    pub(super) index: Arc<Index>,
    /// The listed streams whose identifier and dictionary chunk were read and checked.
    checked: Vec<bool>,
    /// The dictionaries of the 0x21 chunks of up to [`MAX_SEEK_DICTS`] checked streams, by
    /// stream, for later starts in them.
    pub(super) dicts: Vec<(usize, Dict)>,
    /// Set after a start at an entry of an index that lists streams, until the next start: the
    /// reader then checks the streams it reads against those that the index lists
    /// (`SPEC_DICT.md` 3.4).
    pub(super) listed: bool,
    /// The listed stream with a dictionary whose identifier the reader read last, until its
    /// dictionary chunk.
    pub(super) listed_at: Option<StreamInfo>,
    /// The compressed offset of the start, or after that of the last identifier read since: a
    /// listed stream from there to the next identifier, or the end of the input, has no
    /// identifier at its position.
    listed_from: u64,
}

impl Seeking {
    /// The state of a reader with `index`, which reads on from where it is: no entry of the index
    /// started it, so until a start it checks no streams against it.
    pub(super) fn new(index: Arc<Index>) -> Box<Seeking> {
        Box::new(Seeking {
            checked: vec![false; index.streams().len()],
            index,
            dicts: Vec::new(),
            listed: false,
            listed_at: None,
            listed_from: 0,
        })
    }

    /// Reports whether a listed stream starts from `listed_from` up to the compressed offset `c`,
    /// where the reader read no stream identifier (Go `passedListed`).
    pub(super) fn passed_listed(&self, c: u64) -> bool {
        c > 0
            && self
                .index
                .stream_at(c - 1)
                .is_some_and(|k| self.index.streams()[k].offset() >= self.listed_from)
    }

    /// Checks the stream identifier with the body `b` at the compressed offset `pos`, which the
    /// reader has just read after a start at an entry of an index that lists streams (Go
    /// `checkStreamID`): at a listed offset, it must be the listed one, and after one that isn't
    /// listed, no stored entry may come before the next listed offset. No listed offset may come
    /// before it since the last identifier read or the start (`SPEC_DICT.md` A.3).
    pub(super) fn check_stream_id(&mut self, pos: u64, b: &[u8]) -> Result<()> {
        self.listed_at = None;
        if self.passed_listed(pos) {
            return Err(Error::Corrupt.into());
        }
        self.listed_from = pos + 1;
        let ix = &self.index;
        if ix.lenient(pos) {
            return Ok(());
        }
        let ss = ix.streams();
        let k = ix.stream_at(pos);
        if let Some(s) = k.map(|k| &ss[k]).filter(|s| s.offset() == pos) {
            if &b[..MAGIC_BODY.len()] != MAGIC_BODY || &b[MAGIC_BODY.len()..] != s.identifier() {
                return Err(Error::Corrupt.into());
            }
            self.listed_at = s.dict_id().map(|_| *s);
            return Ok(());
        }
        // The entries of the next joined index are those of its own streams.
        let next_k = k.map_or(0, |k| k + 1);
        let next = ss
            .get(next_k)
            .map_or(u64::MAX, |s| s.offset())
            .min(ix.next_link(pos));
        let offs = ix.offsets();
        let mut n = offs.partition_point(|o| o.compressed < pos);
        // At the start of a joined index, the entry is its implicit one, which is not stored.
        if offs.get(n).is_some_and(|o| o.compressed == pos) && ix.link_start(pos) {
            n += 1;
        }
        if offs.get(n).is_some_and(|o| o.compressed < next) {
            return Err(Error::Corrupt.into());
        }
        Ok(())
    }
}

impl ReaderBuilder {
    /// Consume the builder and make a reader of `r` that starts at the uncompressed `offset` of
    /// `index`, an index of the file in `r` whose compressed offset 0 is at offset 0 of `r`. It
    /// reads on to the end of `r`. Equivalent to Go's `Index.NewReader`.
    ///
    /// It decodes from the entry that [`Index::find_entry`] gives. If the index lists the stream
    /// of the entry (chunk 0x41, as the indexes of streams with dictionaries do), it first reads
    /// the stream identifier and the dictionary chunk of the stream, and fails with
    /// [`Error::Corrupt`] if they are not what the index lists (`SPEC_DICT.md` 3.4). A stream that
    /// names its dictionary by ID needs it from [`dicts`](Self::dicts) or the
    /// [resolver](Self::dict_resolver), else this fails with [`Error::DictMissing`]. Entries of
    /// indexes that list no streams start as after a seek of a [`ReadSeeker`]. The index is
    /// shared, so many readers can start in one file.
    ///
    /// # Errors
    /// [`io::ErrorKind::UnexpectedEof`] for an `offset` past the end that the index knows, the
    /// errors of [`build`](Self::build), and those of reading the start of the stream and
    /// skipping to `offset`.
    pub fn build_at<R: Read + Seek>(
        self,
        r: R,
        index: impl Into<Arc<Index>>,
        offset: u64,
    ) -> io::Result<Reader<R>> {
        let mut rd = self.build(r)?;
        rd.seeking = Some(Seeking::new(index.into()));
        let (c, u, k) = rd.entry(offset)?;
        rd.start_entry(c, u, k)?;
        rd.skip(offset - u)?;
        Ok(rd)
    }
}

impl<R: Read + Seek> Reader<R> {
    /// The compressed and uncompressed offsets of the entry of the index at or before the
    /// uncompressed `off`, and the number of its listed stream (Go `Index.FindEntry`).
    fn entry(&self, off: u64) -> io::Result<(u64, u64, Option<usize>)> {
        let ix = &self
            .seeking
            .as_ref()
            .expect("a reader that seeks has an index")
            .index;
        if ix.total_uncompressed().is_some_and(|t| off > t) {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let e = ix.find_entry(off)?;
        let k = e.stream.and_then(|s| ix.stream_at(s.offset()));
        Ok((e.compressed, e.uncompressed, k))
    }

    /// Makes the reader decode from the entry at the compressed offset `c` and the uncompressed
    /// `u`, of the listed stream `k` if any (Go `startEntry`). With a stream, it reads and checks
    /// the identifier and the dictionary chunk of the stream first, gets the dictionary, and
    /// decodes from the entry as if it had read them (`SPEC_DICT.md` 3.4). Other entries start
    /// leniently. On an error, the reader stays where it was.
    pub(super) fn start_entry(&mut self, c: u64, u: u64, k: Option<usize>) -> io::Result<()> {
        let Some(k) = k else {
            return self.start_lenient(c, u);
        };
        let s = self.seeking.as_ref().expect("seeking").index.streams()[k];
        if s.max_block_size() > self.max_block_user {
            return Err(Error::TooLarge.into());
        }
        let d = self.stream_dict(k)?;
        // An entry at the identifier decodes after the dictionary chunk, with the exact size of
        // the stream.
        let exact = c == s.offset();
        let c = if exact { c + s.start_len() } else { c };
        self.r.seek(SeekFrom::Start(c))?;
        let sk = self.seeking.as_mut().expect("seeking");
        (sk.listed, sk.listed_at, sk.listed_from) = (true, None, c);
        (self.dict, self.want_dict) = (d, false);
        (self.max_block, self.simd) = (s.max_block_size(), s.simd());
        (self.header_read, self.expect_eof, self.jumped) = (true, true, !exact);
        self.stream_start = if exact { u..=u } else { 0..=u };
        self.start_at(c, u);
        Ok(())
    }

    /// Makes the reader decode from the compressed offset `c` and the uncompressed `u`, without
    /// the stream identifier before it: until it reads one, it accepts SIMD chunks and blocks up
    /// to the maximum block size of the builder (`SPEC.md` 4.12, Go `startLenient`).
    fn start_lenient(&mut self, c: u64, u: u64) -> io::Result<()> {
        self.r.seek(SeekFrom::Start(c))?;
        // The jump skips the identifier of the target stream, which may differ from the last one
        // read: accept what any identifier allows.  The hash still verifies SIMD chunks.  The
        // stream starts somewhere up to the target.
        self.simd = true;
        self.max_block = self.max_block_user;
        self.stream_start = 0..=u;
        (self.header_read, self.expect_eof, self.jumped) = (true, true, true);
        // Until the next identifier there is no dictionary, so blocks that use one are corrupt
        // (`SPEC_DICT.md` 3.4: entries of a 0x40 index).
        (self.dict, self.want_dict) = (None, false);
        // Only the skipped identifier goes unchecked: check_stream_id exempts the data of joined
        // indexes that list no streams.
        let sk = self.seeking.as_mut().expect("seeking");
        sk.listed = !sk.index.streams().is_empty();
        (sk.listed_at, sk.listed_from) = (None, c);
        self.start_at(c, u);
        Ok(())
    }

    /// Drops the decoded block, so the next chunk, at the compressed `c`, starts at the
    /// uncompressed `u`.
    fn start_at(&mut self, c: u64, u: u64) {
        self.decoded.clear();
        self.decoded_pos = 0;
        self.block_start = u;
        self.cpos = c;
    }

    /// Returns the dictionary of listed stream `k`, which a decoder that starts in the stream
    /// uses (`SPEC_DICT.md` 3.4, Go `streamDict`): that of its 0x21 chunk, or for a 0x22 chunk the
    /// application's.
    fn stream_dict(&mut self, k: usize) -> io::Result<Option<Dict>> {
        let d = self.check_listed(k)?;
        let s = self.seeking.as_ref().expect("seeking").index.streams()[k];
        match s.dict_id() {
            Some(id) if s.dict_chunk_size().is_none() => self.app_dict(id).map(Some),
            _ => Ok(d),
        }
    }

    /// Reads the identifier and the dictionary chunk of listed stream `k` at its offset, and
    /// checks that they are those that the index lists (`SPEC_DICT.md` A.3), unless it did before
    /// and keeps the dictionary of its 0x21 chunk (Go `checkListed`). Returns the dictionary of a
    /// 0x21 chunk.
    fn check_listed(&mut self, k: usize) -> io::Result<Option<Dict>> {
        let sk = self.seeking.as_ref().expect("seeking");
        let s = sk.index.streams()[k];
        if sk.checked[k] {
            if s.dict_chunk_size().is_none() {
                return Ok(None);
            }
            if let Some((_, d)) = sk.dicts.iter().find(|(j, _)| *j == k) {
                return Ok(Some(d.clone()));
            }
        }
        if let Some(n) = s.dict_chunk_size().map(|n| n - CHUNK_HEADER_SIZE) {
            if n > dict::MAX_SIZE {
                return Err(Error::Corrupt.into());
            }
            if n > self.max_dict_size {
                return Err(Error::DictTooLarge.into());
            }
        }
        let mut b = vec![0; s.start_len() as usize];
        self.read_at(&mut b, s.offset())?;
        let id_len = CHUNK_HEADER_SIZE + MAGIC_BODY.len() + s.identifier().len();
        let (id, dc) = b.split_at(id_len);
        if id[0] != CHUNK_TYPE_STREAM_IDENTIFIER
            || read_chunk_len(&id[1..]) != id_len - CHUNK_HEADER_SIZE
            || &id[CHUNK_HEADER_SIZE..][..MAGIC_BODY.len()] != MAGIC_BODY
            || &id[CHUNK_HEADER_SIZE + MAGIC_BODY.len()..] != s.identifier()
        {
            return Err(Error::Corrupt.into());
        }
        let mut d = None;
        if let Some(dict_id) = s.dict_id() {
            let typ = match s.dict_chunk_size() {
                Some(_) => CHUNK_TYPE_DICT,
                None => CHUNK_TYPE_DICT_ID,
            };
            if dc[0] != typ
                || read_chunk_len(&dc[1..]) != dc.len() - CHUNK_HEADER_SIZE
                || dc[CHUNK_HEADER_SIZE..][..8] != dict_id.to_le_bytes()
            {
                return Err(Error::Corrupt.into());
            }
            if typ == CHUNK_TYPE_DICT {
                let dd = self.dict_of(&dc[CHUNK_HEADER_SIZE..])?;
                let sk = self.seeking.as_mut().expect("seeking");
                if sk.dicts.len() == MAX_SEEK_DICTS {
                    sk.dicts.clear();
                }
                sk.dicts.push((k, dd.clone()));
                d = Some(dd);
            }
        }
        self.seeking.as_mut().expect("seeking").checked[k] = true;
        Ok(d)
    }

    /// Reads `b.len()` bytes of the source at the compressed offset `off`, and leaves the source
    /// where it was. If it can't go back, the reader stops, as it would read on from elsewhere.
    fn read_at(&mut self, b: &mut [u8], off: u64) -> io::Result<()> {
        let pos = self.r.stream_position()?;
        let res = self
            .r
            .seek(SeekFrom::Start(off))
            .and_then(|_| self.r.read_exact(b))
            .map_err(|e| match e.kind() {
                io::ErrorKind::UnexpectedEof => Error::Corrupt.into(),
                _ => e,
            });
        if let Err(e) = self.r.seek(SeekFrom::Start(pos)) {
            let e = app_err(e);
            self.err = Some(clone_io_err(&e));
            return res.and(Err(e));
        }
        res
    }
}

/// Reports whether `e` is the error of a skip past the end of the input, which the reader keeps
/// without a payload, unlike errors that only have its kind, as from a resolver.
fn is_end_of_input(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::UnexpectedEof && e.get_ref().is_none()
}

/// Reports whether `e` reports a missing dictionary.
fn is_dict_missing(e: &io::Error) -> bool {
    matches!(
        e.get_ref().and_then(|i| i.downcast_ref::<Error>()),
        Some(Error::DictMissing(_))
    )
}

/// Random-access wrapper around a [`Reader`].
///
/// Construct via [`ReadSeeker::new`] or [`ReadSeeker::with_index`].  The underlying input must implement
/// both [`Read`] and [`Seek`].  An index is required — either passed in as
/// bytes or loaded from the end of the stream on construction.
/// Compressed offset 0 of the index is at offset 0 of the input.
///
/// A seek through an index that lists streams, as the indexes of streams with dictionaries do,
/// reads and checks the identifier and the dictionary chunk of the stream it seeks into first, as
/// [`ReaderBuilder::build_at`] does. The `ReadSeeker` keeps up to 8 dictionaries it read for later
/// seeks into their streams. If the stream names its dictionary by ID, and the reader has none
/// with that ID, the seek fails with [`Error::DictMissing`](super::Error::DictMissing), and the
/// reader stays where it was. A read that stops at a missing dictionary stops reads in its stream
/// only: seeks go on.
///
/// A seek through other indexes skips the target stream's identifier, so until
/// the next identifier SIMD chunks and blocks up to
/// [`ReaderBuilder::max_block_size`](super::ReaderBuilder::max_block_size)
/// are accepted, blocks that use a dictionary are not, and the stream size in the next EOF chunk
/// is only checked to lie between the size decoded from the index entry to there and the
/// uncompressed offset there.
///
/// `ReadSeeker` implements [`Read`] (forwarded to the inner reader) and
/// [`Seek`] (interpreted as uncompressed offsets, never compressed).  See
/// [`ReadSeeker::read_at`] for the [`std::io::Read`] + offset hybrid.
///
/// # Example
///
/// Read one line from the middle of a stream. The reader decodes the block that holds the line.
/// It skips the blocks before it without decoding them.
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
    /// Its `seeking` holds the index.
    reader: Reader<R>,
}

impl<R: Read + Seek> ReadSeeker<R> {
    /// Wrap `reader` with seek support, loading the index from the end of the underlying source
    /// via [`Index::load_stream`]. The source's seek position before the call is preserved. A
    /// reader made by [`ReaderBuilder::build_at`] keeps its index.
    pub fn new(mut reader: Reader<R>) -> io::Result<Self> {
        if reader.seeking.is_none() {
            let mut index = Index::default();
            let pos = reader.r.stream_position()?;
            let res = index.load_stream(&mut reader.r);
            // Always restore the underlying position before propagating.
            let restore = reader.r.seek(SeekFrom::Start(pos));
            res?;
            restore?;
            reader.seeking = Some(Seeking::new(Arc::new(index)));
        }
        Ok(Self { reader })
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
    ///
    /// Reads go on from where `reader` is, which no entry of the index started: until a seek,
    /// they check no streams against it.
    pub fn with_index(mut reader: Reader<R>, index_bytes: &[u8]) -> io::Result<Self> {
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
        reader.seeking = Some(Seeking::new(Arc::new(index)));
        Ok(Self { reader })
    }

    /// Borrow the loaded index (e.g. for tooling / JSON dump).
    pub fn index(&self) -> &Index {
        &self.seeking().index
    }

    fn seeking(&self) -> &Seeking {
        self.reader
            .seeking
            .as_deref()
            .expect("a ReadSeeker has an index")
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

    /// The uncompressed offset that `pos` selects, which must not be past the end that the index
    /// knows.
    fn target(&self, pos: SeekFrom) -> io::Result<u64> {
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
                let total = self.index().total_uncompressed().ok_or_else(|| {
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
        // Past-end is an error (the infallible `Index::find` would otherwise
        // clamp to the last block). Only enforceable when the total is known.
        if self
            .index()
            .total_uncompressed()
            .is_some_and(|t| abs_off as u64 > t)
        {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
        }
        Ok(abs_off as u64)
    }

    /// Seeks as Go's `ReadSeeker.Seek`. On an error the reader stays where it was, also when it
    /// was stopped at a missing dictionary.
    fn seek_uncompressed(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let stopped = self.reader.err.take();
        let mut in_block = true;
        if let Some(e) = &stopped {
            // The end of the input, and a missing dictionary, only stop reads in their stream.
            // After a missing dictionary, the source is past the chunk that names it, so only
            // the index goes on.
            let missing = is_dict_missing(e);
            if !is_end_of_input(e) && !missing {
                let ret = clone_io_err(e);
                self.reader.err = stopped;
                return Err(ret);
            }
            in_block = !missing;
        }
        let abs_off = match self.target(pos) {
            Ok(off) => off,
            Err(e) => {
                self.reader.err = stopped;
                return Err(e);
            }
        };

        // Inside the current block, or at its end where the source already is. Before the reader
        // has read from the source, the source may be anywhere: with `ignore_stream_id` it has
        // `header_read` from the start, so it also needs a decoded block.
        let block_start = self.reader.block_start;
        let block_end = block_start + self.reader.decoded.len() as u64;
        if in_block
            && self.reader.header_read
            && !self.reader.decoded.is_empty()
            && (block_start..=block_end).contains(&abs_off)
        {
            self.reader.decoded_pos = (abs_off - block_start) as usize;
            return Ok(abs_off);
        }

        let pos = self.reader.current_offset();
        let Err((moved, e)) = self.seek_index(abs_off) else {
            return Ok(abs_off);
        };
        // The reader stays where it was, also stopped at a missing dictionary. A failed skip
        // moved it, so it goes back, where it read before. If that fails too, it stays stopped
        // with the error of the skip. Stopped at a missing dictionary, it was at the start of
        // that stream, where only seeks go on: it stays there.
        if moved {
            self.reader.err = None;
            if self.seek_index(pos).is_err() {
                self.reader.err = Some(clone_io_err(&e));
                if stopped.as_ref().is_some_and(is_dict_missing) {
                    self.reader.start_at(self.reader.cpos, pos);
                    self.reader.err = stopped.as_ref().map(clone_io_err);
                }
            }
        }
        if self.reader.err.is_none() {
            self.reader.err = stopped;
        }
        Err(e)
    }

    /// Moves the reader to the entry of the index at or before `off`, and skips forward to `off`
    /// (Go `seekIndex`). An error reports whether the reader moved.
    fn seek_index(&mut self, off: u64) -> std::result::Result<(), (bool, io::Error)> {
        let (c, u, k) = self.reader.entry(off).map_err(|e| (false, e))?;
        self.reader.start_entry(c, u, k).map_err(|e| (false, e))?;
        self.reader.skip(off - u).map_err(|e| (true, e))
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
