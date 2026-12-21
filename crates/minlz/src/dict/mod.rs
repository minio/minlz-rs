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

//! Dictionaries ([`SPEC_DICT.md`] v1.2): data that blocks start from.
//!
//! A dictionary has a *content* of up to 128 KiB that blocks copy from as if it had been decoded
//! just before them. It may also have a *phrase book* of up to 65535 short entries that blocks
//! copy whole by number, *dictionary tables* that SIMD blocks select instead of coding their own,
//! a *repeat position* in the content, and a *comment*.
//!
//! The data of a [`Dict`] is immutable, so one can be shared by any number of encoders and
//! decoders.
//! [`DictBuilder`] builds dictionaries from samples of the data that they will compress.
//!
//! [`SPEC_DICT.md`]: https://github.com/minio/minlz/blob/main/SPEC_DICT.md

use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use crate::block::format::{get_uvarint, put_uvarint};
use crate::block::{self, EncodeOptions, Level, MAX_BLOCK_SIZE};
use crate::{Error, xxh3};

mod build;
mod decode;
pub(crate) mod encode;
#[cfg(fuzzing)]
mod fuzz;
mod phrases;
mod tables;
#[cfg(test)]
mod tests;

pub use build::{DictBuild, DictBuilder, ReadAt};
pub use decode::DictDecoder;
#[cfg(any(test, fuzzing))]
pub(crate) use decode::FORCE_PLACE;
#[cfg(test)]
pub(crate) use decode::decode_ways;
#[cfg(fuzzing)]
pub use fuzz::FuzzSections;
pub(crate) use phrases::{PhraseChains, PhraseTab};
pub(crate) use tables::DictTables;

/// The largest content a dictionary can have: 128 KiB.
pub const MAX_DICT_CONTENT_SIZE: usize = 128 << 10;

/// The longest entry of a phrase book.
pub(crate) const MAX_ENTRY: usize = 64;
/// The largest decoded phrase book: the count, 65535 lengths and as many entries of 64 bytes.
const MAX_PHRASE_BOOK: usize = 2 + 65535 + 65535 * MAX_ENTRY;
/// The number of zero bytes after the decoded content and phrase book, so copies can read past
/// them.
pub(crate) const PAD: usize = 64;
// The classic decoder copies entries as PAD bytes, the SIMD loops as 64.
const _: () = assert!(PAD >= MAX_ENTRY && PAD >= 64);
const ID_SIZE: usize = 8;
const MAX_COMMENT: usize = 16 << 10;
/// Bounds the size of a dictionary: the ID, the flags, the comment, the repeat position, 19 tables
/// of at most 129 bytes, and the blocks of the phrase book and the content, with every varint in
/// 10 bytes.
pub(crate) const MAX_SIZE: usize = ID_SIZE
    + 1
    + (10 + 11 + MAX_COMMENT)
    + 10
    + (10 + 5 + 19 * 129)
    + (10 + 11 + MAX_PHRASE_BOOK)
    + (11 + MAX_DICT_CONTENT_SIZE);

const FLAG_REPEAT: u8 = 1 << 0;
const FLAG_TABLES: u8 = 1 << 1;
const FLAG_PHRASES: u8 = 1 << 2;
const FLAG_COMMENT: u8 = 1 << 3;

/// Block types of blocks that use a dictionary (`SPEC_DICT.md` 2).
pub(crate) const SIMD_DICT_BLOCK_TYPE: u8 = 2;
pub(crate) const MINLZ_DICT_BLOCK_TYPE: u8 = 3;
pub(crate) const SIMD_PHRASE_BLOCK_TYPE: u8 = 4;
pub(crate) const MINLZ_PHRASE_BLOCK_TYPE: u8 = 5;

/// A dictionary (`SPEC_DICT.md`), made by [`Dict::parse`] or [`Dict::from_content`].
///
/// Its data is immutable and it is cheap to clone, so it can be shared by any number of encoders
/// and decoders, on any number of threads. Clones share the tables and buffers that encoders keep
/// with the dictionary, which [`Dict::set_max_idle_tables`] limits.
#[derive(Clone)]
pub struct Dict {
    inner: Arc<Inner>,
}

struct Inner {
    /// Tells this dictionary from all others made by the process (see [`Dict::tag`]).
    serial: u64,
    /// The dictionary as parsed or created, which [`Dict::as_bytes`] returns.
    stored: Box<[u8]>,
    /// `stored` without its comment, which streams embed, or `None` if it has no comment.
    bare: Option<Box<[u8]>>,
    id: u64,
    comment: Box<str>,
    content: Padded,
    /// The repeat offset that blocks start with, at least 1.
    repeat: usize,
    /// The dictionary tables, if any.
    tables: Option<DictTables>,
    phrases: Option<Phrases>,
    /// The tables and buffers of the encoders, built at first use.
    enc: OnceLock<Box<encode::DictEnc>>,
    /// The idle entries each pool of `enc` keeps, shared with the Ultra snapshots (see
    /// [`Dict::set_max_idle_tables`]). Outside `enc`, so setting it builds no encoder state.
    keep: Arc<AtomicUsize>,
}

/// Decoded bytes followed by [`PAD`] zero bytes.
pub(crate) struct Padded {
    buf: Box<[u8]>,
    len: usize,
}

impl Padded {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// The bytes and the padding after them.
    pub(crate) fn padded(&self) -> &[u8] {
        &self.buf
    }
}

/// A decoded phrase book (`SPEC_DICT.md` 1.4).
pub(crate) struct Phrases {
    /// The decoded phrase book: the count, the lengths and the bytes of the entries.
    buf: Padded,
    /// Each entry number's offset in `buf`, or'ed with its length << 24. Numbers from the count up
    /// have length 0, as the format says.
    dir: Box<[u32; 65536]>,
    count: usize,
    /// The indexes of the encoders, built at first use.
    index: phrases::Indexes,
}

impl Phrases {
    /// The number of entries.
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// The decoded phrase book, with [`PAD`] zero bytes after it.
    pub(crate) fn book(&self) -> &[u8] {
        self.buf.padded()
    }

    /// Each entry number's offset in [`Phrases::book`] or'ed with its length << 24. Every offset
    /// is at most the size of the phrase book, so [`PAD`] bytes are readable at it, which the
    /// decoders rely on for safety.
    pub(crate) fn dir(&self) -> &[u32; 65536] {
        &self.dir
    }

    /// The bytes of entry `idx`; empty for numbers from the count up.
    #[cfg_attr(
        not(any(test, fuzzing)),
        expect(dead_code, reason = "the tests and the fuzzers read entries")
    )]
    pub(crate) fn entry(&self, idx: u16) -> &[u8] {
        let v = self.dir[idx as usize] as usize;
        let off = v & ((1 << 24) - 1);
        &self.buf.bytes()[off..off + (v >> 24)]
    }
}

/// Describes the sections of a dictionary (`SPEC_DICT.md` 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct DictInfo {
    /// The size of the content.
    pub content_size: usize,
    /// The repeat position in the content, if the dictionary has one.
    pub repeat_position: Option<usize>,
    /// The number of entries of the phrase book, if the dictionary has one.
    pub phrase_entries: Option<usize>,
    /// The sum of the lengths of the entries of the phrase book, if the dictionary has one.
    pub phrase_bytes: Option<usize>,
    /// The numbers of dictionary tables of the tokens, literal lengths, offset symbols, escapes
    /// and literals.
    pub tables: [usize; 5],
    /// The size of the comment in bytes, 0 without one.
    pub comment_size: usize,
}

/// A block that uses a dictionary, from [`Dict::block_header`].
pub(crate) struct DictBlock<'a> {
    /// The block type, 2-5.
    pub(crate) typ: u8,
    /// The decoded size of the block, without the content.
    pub(crate) size: usize,
    /// The block from its header varint.
    pub(crate) header: &'a [u8],
    /// The block after its header varint.
    pub(crate) body: &'a [u8],
}

/// Formats a dictionary ID for people: 16 hex digits in groups of 4, as mz names dictionary files.
pub(crate) struct IdDisplay(pub(crate) u64);

impl fmt::Display for IdDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let id = self.0;
        write!(
            f,
            "{:04x}-{:04x}-{:04x}-{:04x}",
            id >> 48,
            (id >> 32) & 0xffff,
            (id >> 16) & 0xffff,
            id & 0xffff
        )
    }
}

impl fmt::Debug for Dict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dict")
            .field("id", &format_args!("{}", IdDisplay(self.id())))
            .field("info", &self.info())
            .finish_non_exhaustive()
    }
}

impl Dict {
    /// Parses a serialized dictionary, and checks all of it (`SPEC_DICT.md` A.1).
    ///
    /// Equivalent to Go's `ParseDict`.
    ///
    /// # Errors
    /// [`Error::Corrupt`] if `b` is not a valid dictionary, and [`Error::Unsupported`] if it sets
    /// flags of a later format version.
    pub fn parse(b: &[u8]) -> Result<Dict, Error> {
        if b.len() > MAX_SIZE {
            return Err(Error::Corrupt("dictionary too large"));
        }
        parse(b.into())
    }

    /// Returns a dictionary with only `content`, at most [`MAX_DICT_CONTENT_SIZE`] bytes, and the
    /// repeat position `repeat` in it, if any.
    ///
    /// It is stored in the form of `SPEC_DICT.md` Appendix B, so the same content and repeat
    /// position always get the same ID, in every implementation that stores it so. Equivalent to
    /// Go's `NewDict`, with `None` for a negative repeat.
    ///
    /// # Errors
    /// [`Error::DictTooLarge`] if `content` is larger than [`MAX_DICT_CONTENT_SIZE`], and
    /// [`Error::InvalidInput`] if `repeat` is not in it.
    pub fn from_content(content: &[u8], repeat: Option<usize>) -> Result<Dict, Error> {
        if content.len() > MAX_DICT_CONTENT_SIZE {
            return Err(Error::DictTooLarge);
        }
        let mut b = vec![0; ID_SIZE];
        match repeat {
            Some(r) if r >= content.len() => {
                return Err(Error::InvalidInput("repeat position is not in the content"));
            }
            Some(r) => {
                b.push(FLAG_REPEAT);
                put_uvarint(&mut b, r as u64);
            }
            None => b.push(0),
        }
        block::encode_uncompressed(&mut b, content);
        let id = xxh3::hash(&b[ID_SIZE..]);
        b[..ID_SIZE].copy_from_slice(&id.to_le_bytes());
        parse(b.into())
    }

    /// Returns the ID of the dictionary: the XXH3 hash of its bytes after the ID, without the
    /// comment (`SPEC_DICT.md` 1.1). Dictionaries that differ only in their comments have the
    /// same ID.
    ///
    /// IDs have 64 bits, so they are not globally unique: among n different dictionaries, two
    /// share an ID with a probability of about n²/2^65. Don't mix more dictionaries in one
    /// context, such as those given to one stream reader, than that risk allows. The hash is not
    /// cryptographic: a dictionary with a given ID is easy to make, so an ID doesn't prove where a
    /// dictionary came from.
    pub fn id(&self) -> u64 {
        self.inner.id
    }

    /// Returns the serialized dictionary, with its comment, which [`Dict::parse`] reads.
    pub fn as_bytes(&self) -> &[u8] {
        &self.inner.stored
    }

    /// Returns the comment of the dictionary, or `""` if it has none.
    pub fn comment(&self) -> &str {
        &self.inner.comment
    }

    /// Returns a copy of the dictionary with the comment `text` instead of its own, or without a
    /// comment if `text` is empty. The copy has the same ID.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if `text` is longer than 16384 bytes.
    pub fn with_comment(&self, text: &str) -> Result<Dict, Error> {
        if text.len() > MAX_COMMENT {
            return Err(Error::InvalidInput("comment longer than 16384 bytes"));
        }
        let bare = self.bare();
        if text.is_empty() {
            return parse(bare.into());
        }
        // Stored as it is, the comment can be read in the file.
        let mut blk = Vec::with_capacity(2 + text.len());
        block::encode_uncompressed(&mut blk, text.as_bytes());
        let mut b = Vec::with_capacity(bare.len() + 10 + blk.len());
        b.extend_from_slice(&bare[..ID_SIZE]);
        b.push(bare[ID_SIZE] | FLAG_COMMENT);
        put_uvarint(&mut b, blk.len() as u64);
        b.extend_from_slice(&blk);
        b.extend_from_slice(&bare[ID_SIZE + 1..]);
        parse(b.into())
    }

    /// Returns the size of the content. In streams, blocks hold the block size minus this.
    pub fn content_size(&self) -> usize {
        self.inner.content.len
    }

    /// Describes the sections of the dictionary.
    pub fn info(&self) -> DictInfo {
        let d = &*self.inner;
        // Only the flag tells a repeat position at the last byte from none: both give repeat
        // offset 1.
        let repeat_position =
            (d.stored[ID_SIZE] & FLAG_REPEAT != 0).then(|| d.content.len - d.repeat);
        let tables = d.tables.as_ref().map_or([0; 5], DictTables::counts);
        DictInfo {
            content_size: d.content.len,
            repeat_position,
            phrase_entries: d.phrases.as_ref().map(|p| p.count),
            phrase_bytes: d.phrases.as_ref().map(|p| p.buf.len - 2 - p.count),
            tables,
            comment_size: d.comment.len(),
        }
    }

    /// Encodes `src` as a block that may use the dictionary (`SPEC_DICT.md` 2), *replacing* the
    /// contents of `dst`. `opts` are the [`EncodeOptions`] of the SIMD levels, `None` for none.
    ///
    /// # Errors
    /// [`Error::TooLarge`] if the content and `src` don't fit in a block together:
    /// `content_size() + src.len()` exceeds [`MAX_BLOCK_SIZE`]. [`Error::InvalidInput`] if a step
    /// of `opts` is out of range, also at the levels the options don't apply to.
    pub fn encode(
        &self,
        dst: &mut Vec<u8>,
        src: &[u8],
        level: Level,
        opts: Option<&EncodeOptions>,
    ) -> Result<(), Error> {
        dst.clear();
        self.append_encoded(dst, src, level, opts)
    }

    /// Encodes `src` as a block that may use the dictionary, *appending* to `dst`.
    ///
    /// # Errors
    /// As [`encode`](Self::encode).
    pub fn append_encoded(
        &self,
        dst: &mut Vec<u8>,
        src: &[u8],
        level: Level,
        opts: Option<&EncodeOptions>,
    ) -> Result<(), Error> {
        let opts = opts.copied().unwrap_or_default();
        opts.check().map_err(Error::InvalidInput)?;
        if level.is_simd() {
            encode::encode_simd(self, dst, src, level, &opts)
        } else {
            encode::encode_minlz(self, dst, src, level)
        }
    }

    /// Decodes a block that may use the dictionary into `dst`. Blocks of type 0 and 1 decode as
    /// with [`decode`](crate::decode).
    ///
    /// On success `dst` holds the decoded bytes; on error it is empty.
    ///
    /// Most blocks decode faster after a copy of the content than with the content where it is
    /// in the dictionary, even with the copy of their output to `dst`. So each thread keeps a
    /// buffer with the content of the dictionary it last decoded a block of there. Small blocks of
    /// other dictionaries decode in place, as do blocks of the types that gain nothing. A thread
    /// that decodes many blocks of one dictionary saves the copy of the output with a
    /// [`DictDecoder`] ([`Dict::decoder`]).
    ///
    /// # Errors
    /// [`Error::Corrupt`] if `src` is not a valid block with this dictionary, such as one that
    /// uses a phrase book it lacks, [`Error::Unsupported`] for block types of a later format
    /// version, and [`Error::TooLarge`] as [`decode`](crate::decode) gives it.
    pub fn decode(&self, dst: &mut Vec<u8>, src: &[u8]) -> Result<(), Error> {
        self.decode_at(dst, 0, src)
    }

    /// Appends the decoded form of a block that may use the dictionary to `dst`. On error `dst`
    /// is unchanged.
    ///
    /// # Errors
    /// As [`decode`](Self::decode).
    pub fn append_decoded(&self, dst: &mut Vec<u8>, src: &[u8]) -> Result<(), Error> {
        self.decode_at(dst, dst.len(), src)
    }

    /// Decodes `src` into `dst` from `start`, keeping `dst[..start]`, all `dst` keeps on error.
    fn decode_at(&self, dst: &mut Vec<u8>, start: usize, src: &[u8]) -> Result<(), Error> {
        match self
            .block_header(src)
            .inspect_err(|_| dst.truncate(start))?
        {
            None => block::decode_at(dst, start, src),
            Some(b) => decode::decode_at(dst, start, self, &b),
        }
    }

    /// Returns a decoder of blocks that may use the dictionary, which keeps a copy of the content
    /// and the output of the last block in a buffer of its own: blocks decode as with
    /// [`Dict::decode`], without the copy of the output. See [`DictDecoder`] for when to use it.
    #[must_use]
    pub fn decoder(&self) -> DictDecoder {
        DictDecoder::new(self)
    }

    /// Returns the block `src`, which starts with its indicator byte, if it uses a dictionary
    /// (types 2-5), and `None` for blocks that don't, whatever their header, which
    /// [`decode`](crate::decode) handles.
    pub(crate) fn block_header<'a>(&self, src: &'a [u8]) -> Result<Option<DictBlock<'a>>, Error> {
        if src.len() < 2 || src[0] != 0 {
            return Ok(None);
        }
        let header = &src[1..];
        let Some((v, n)) = get_uvarint(header) else {
            return Ok(None);
        };
        if v >> 24 < SIMD_DICT_BLOCK_TYPE as u64 || v > u32::MAX as u64 {
            return Ok(None);
        }
        let typ = (v >> 24) as u8;
        let size = (v & ((1 << 24) - 1)) as usize;
        if typ > MINLZ_PHRASE_BLOCK_TYPE {
            return Err(Error::Unsupported);
        }
        if size == 0 || size > MAX_BLOCK_SIZE - self.content_size() {
            return Err(Error::Corrupt("bad size of a dictionary block"));
        }
        if typ >= SIMD_PHRASE_BLOCK_TYPE && self.inner.phrases.is_none() {
            return Err(Error::Corrupt(
                "block uses a phrase book the dictionary lacks",
            ));
        }
        Ok(Some(DictBlock {
            typ,
            size,
            header,
            body: &header[n..],
        }))
    }

    /// The dictionary as stored without its comment, which streams embed.
    pub(crate) fn bare(&self) -> &[u8] {
        self.inner.bare.as_deref().unwrap_or(&self.inner.stored)
    }

    /// The content, with [`PAD`] zero bytes after it.
    pub(crate) fn content(&self) -> &Padded {
        &self.inner.content
    }

    /// The repeat offset that blocks start with, at least 1.
    pub(crate) fn repeat(&self) -> usize {
        self.inner.repeat
    }

    /// The dictionary tables, if any.
    pub(crate) fn tables(&self) -> Option<&DictTables> {
        self.inner.tables.as_ref()
    }

    pub(crate) fn phrases(&self) -> Option<&Phrases> {
        self.inner.phrases.as_ref()
    }

    /// Returns a tag that tells this dictionary and its clones from every other dictionary that
    /// the process makes, without keeping it alive.
    pub(crate) fn tag(&self) -> DictTag {
        DictTag(self.inner.serial)
    }

    /// Reports whether t is the tag of this dictionary, not merely of one with the same ID.
    pub(crate) fn is(&self, t: &DictTag) -> bool {
        self.inner.serial == t.0
    }

    /// Estimates the memory of the dictionary as a reader parsed it (Go `dictHeld`): the stored
    /// bytes, also without the comment if it has one, the comment, the content, the tables, and
    /// the phrase book with the directory of all 65536 entry numbers.
    pub(crate) fn held(&self) -> usize {
        let d = &*self.inner;
        512 + d.stored.len()
            + d.bare.as_ref().map_or(0, |b| b.len())
            + d.comment.len()
            + d.content.buf.len()
            + d.tables.as_ref().map_or(0, |_| 40 << 10)
            + d.phrases
                .as_ref()
                .map_or(0, |p| p.buf.buf.len() + 4 * p.dir.len())
    }
}

/// Tells a dictionary from others (see [`Dict::tag`]): a number that no other dictionary of the
/// process gets, as 64 bits don't wrap.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DictTag(u64);

fn corrupt() -> Error {
    Error::Corrupt("invalid dictionary")
}

/// Parses and checks the dictionary `b`, and keeps it.
fn parse(stored: Box<[u8]>) -> Result<Dict, Error> {
    let b = &stored[..];
    // The smallest dictionary is the ID, the flags and the single byte of an empty content.
    if b.len() < ID_SIZE + 2 {
        return Err(corrupt());
    }
    let id = u64::from_le_bytes(b[..ID_SIZE].try_into().expect("8 bytes"));
    let mut flags = b[ID_SIZE];
    let mut rest = &b[ID_SIZE + 1..];
    let mut comment = None;
    if flags & FLAG_COMMENT != 0 {
        comment = Some(section(&mut rest)?);
        flags &= !FLAG_COMMENT;
    }
    // The ID hashes the flags without the comment's, and what follows the comment.
    let hashed = rest;
    let mut h = xxh3::Hasher::new();
    h.write(&[flags]);
    h.write(hashed);
    if h.sum64() != id {
        return Err(Error::Corrupt("dictionary ID does not match"));
    }
    if flags & !(FLAG_REPEAT | FLAG_TABLES | FLAG_PHRASES) != 0 {
        return Err(Error::Unsupported);
    }
    let mut pos = None;
    if flags & FLAG_REPEAT != 0 {
        match get_uvarint(rest) {
            Some((v, n)) if v < MAX_DICT_CONTENT_SIZE as u64 => {
                pos = Some(v as usize);
                rest = &rest[n..];
            }
            _ => return Err(corrupt()),
        }
    }
    let tables = if flags & FLAG_TABLES != 0 {
        Some(section(&mut rest)?)
    } else {
        None
    };
    let phrases = if flags & FLAG_PHRASES != 0 {
        Some(section(&mut rest)?)
    } else {
        None
    };
    let content = section_block(rest, MAX_DICT_CONTENT_SIZE)?;
    let repeat = match pos {
        Some(p) if p >= content.len => return Err(corrupt()),
        Some(p) => content.len - p,
        None => 1,
    };
    let tables = tables.map(DictTables::parse).transpose()?;
    let phrases = phrases.map(parse_phrases).transpose()?;
    let comment = match comment {
        Some(c) => {
            let c = section_block(c, MAX_COMMENT)?;
            std::str::from_utf8(c.bytes())
                .map_err(|_| corrupt())?
                .into()
        }
        None => "".into(),
    };
    let bare = (b[ID_SIZE] & FLAG_COMMENT != 0).then(|| {
        [&b[..ID_SIZE], &[flags], hashed]
            .concat()
            .into_boxed_slice()
    });
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let d = Inner {
        serial: SERIAL.fetch_add(1, Ordering::Relaxed),
        id,
        bare,
        comment,
        content,
        repeat,
        tables,
        phrases,
        stored,
        enc: OnceLock::new(),
        keep: Arc::new(AtomicUsize::new(encode::default_keep())),
    };
    Ok(Dict { inner: Arc::new(d) })
}

/// Splits a section off `rest`: a uvarint size and that many bytes.
fn section<'a>(rest: &mut &'a [u8]) -> Result<&'a [u8], Error> {
    let r = *rest;
    let (v, n) = get_uvarint(r).ok_or_else(corrupt)?;
    if v > (r.len() - n) as u64 {
        return Err(corrupt());
    }
    let (s, tail) = r[n..].split_at(v as usize);
    *rest = tail;
    Ok(s)
}

/// Decodes the block of a section (`SPEC_DICT.md` 1.6), a block of type 0 or 1 that decodes to at
/// most `limit` bytes.
fn section_block(b: &[u8], limit: usize) -> Result<Padded, Error> {
    // decode rejects blocks that use a dictionary, after decoded_len bounds the allocation.
    let size = match block::decoded_len(b) {
        Ok(n) if n <= limit => n,
        _ => return Err(corrupt()),
    };
    let mut out = Vec::with_capacity(size + PAD);
    block::decode(&mut out, b).map_err(|_| corrupt())?;
    out.resize(size + PAD, 0);
    Ok(Padded {
        buf: out.into(),
        len: size,
    })
}

/// Decodes and checks the phrase book block `b` (`SPEC_DICT.md` 1.4).
fn parse_phrases(b: &[u8]) -> Result<Phrases, Error> {
    let buf = section_block(b, MAX_PHRASE_BOOK)?;
    let bytes = buf.bytes();
    if bytes.len() < 2 {
        return Err(corrupt());
    }
    let count = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
    if bytes.len() < 2 + count {
        return Err(corrupt());
    }
    // Numbers from the count up stay 0: length 0, which copies nothing.
    let mut dir: Box<[u32; 65536]> = vec![0; 65536]
        .into_boxed_slice()
        .try_into()
        .expect("65536 entries");
    let mut off = 2 + count;
    for (d, &l) in dir.iter_mut().zip(&bytes[2..2 + count]) {
        if l as usize > MAX_ENTRY {
            return Err(corrupt());
        }
        *d = off as u32 | (l as u32) << 24;
        off += l as usize;
    }
    if off != bytes.len() {
        return Err(corrupt());
    }
    Ok(Phrases {
        buf,
        dir,
        count,
        index: Default::default(),
    })
}
