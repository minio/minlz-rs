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

use core::fmt;

use super::minlz::{decode_block, decode_minlz, decode_type0};
use super::pivco::PivcoTable;
use super::simd::{
    MODE_CLASS_LENGTHS, MODE_CODE_LENGTHS, MODE_DELTA_LENGTHS, SIMD_STREAMS, STREAM_ESCAPES,
    STREAM_LIT_LENS, STREAM_LITERALS, STREAM_OFFSETS, STREAM_TOKENS, SimdWalker, decode_simd,
    decode_simd_block, read_table,
};
use super::xxh3::xxh3_64;
use super::{MAX_BLOCK_SIZE, uvarint};

/// The largest content of a dictionary (SPEC_DICT.md 1.5).
pub(super) const MAX_DICT_CONTENT: usize = 128 << 10;
/// The longest entry of a phrase book (SPEC_DICT.md 1.4).
pub(super) const MAX_ENTRY: usize = 64;
/// The largest decoded phrase book: the count, and 65535 lengths and entries.
pub(super) const MAX_PHRASE_BOOK: usize = 2 + 65535 + 65535 * MAX_ENTRY;
/// The largest comment (SPEC_DICT.md 1.7).
pub(super) const MAX_COMMENT: usize = 16384;

/// The streams of the dictionary tables, in their order (SPEC_DICT.md 1.3).
pub(super) const TABLE_STREAMS: [usize; 5] = [
    STREAM_TOKENS,
    STREAM_LIT_LENS,
    STREAM_OFFSETS,
    STREAM_ESCAPES,
    STREAM_LITERALS,
];

/// The dictionary tables of each stream, with their modes, indexed like the streams of a SIMD
/// block. The offset bits have none.
type Tables = [Vec<(usize, PivcoTable)>; STREAM_LITERALS + 1];

/// A dictionary, as specified in SPEC_DICT.md, made by [`parse_dict`].
pub struct RefDict {
    id: u64,
    comment: String,
    pub(super) content: Vec<u8>,
    /// The repeat offset that blocks start with (SPEC_DICT.md 2.1).
    pub(super) repeat: usize,
    /// The repeat position (SPEC_DICT.md 1.2).
    pos: Option<usize>,
    pub(super) tables: Tables,
    /// The entries of the phrase book, if the dictionary has one (SPEC_DICT.md 1.4).
    pub(super) entries: Option<Vec<Vec<u8>>>,
}

/// A dictionary table (SPEC_DICT.md 1.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DictTable {
    /// 2 for code lengths, 3 for class lengths, and 4 for class lengths of the delta layout of the
    /// literals.
    pub mode: usize,
    /// The code length of each value, 0 for values without a code.
    pub lens: [u8; 256],
}

impl fmt::Debug for RefDict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RefDict")
            .field("id", &format_args!("{:016x}", self.id))
            .field("comment", &self.comment)
            .field("content", &self.content.len())
            .field("repeat", &self.repeat)
            .field("entries", &self.entries.as_ref().map(Vec::len))
            .field("tables", &TABLE_STREAMS.map(|k| self.tables[k].len()))
            .finish()
    }
}

impl RefDict {
    /// Returns the ID of the dictionary (SPEC_DICT.md 1.1).
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Returns the comment, or "" without one (SPEC_DICT.md 1.7).
    pub fn comment(&self) -> &str {
        &self.comment
    }

    /// Returns the content (SPEC_DICT.md 1.5).
    pub fn content(&self) -> &[u8] {
        &self.content
    }

    /// Returns the repeat position, if the dictionary has one (SPEC_DICT.md 1.2).
    pub fn repeat_position(&self) -> Option<usize> {
        self.pos
    }

    /// Returns the repeat offset that blocks start with: the size of the content minus the repeat
    /// position, or 1 without one (SPEC_DICT.md 2.1).
    pub fn repeat_offset(&self) -> usize {
        self.repeat
    }

    /// Returns the entries of the phrase book, or None if the dictionary has none
    /// (SPEC_DICT.md 1.4).
    pub fn entries(&self) -> Option<&[Vec<u8>]> {
        self.entries.as_deref()
    }

    /// Returns the dictionary tables of the tokens, literal lengths, offset symbols, escapes and
    /// literals, in this order, and each stream's in the order of the dictionary
    /// (SPEC_DICT.md 1.3).
    pub fn tables(&self) -> [Vec<DictTable>; 5] {
        TABLE_STREAMS.map(|k| {
            self.tables[k]
                .iter()
                .map(|(mode, t)| DictTable {
                    mode: *mode,
                    lens: *t.lens(),
                })
                .collect()
        })
    }
}

/// A reference parser of dictionaries, as specified in SPEC_DICT.md. It checks all of the
/// dictionary, with the checks of SPEC_DICT.md A.1. It is not optimized for speed, but for
/// readability.
pub fn parse_dict(b: &[u8]) -> Result<RefDict, String> {
    const SHORT: &str = "dictionary ends before its content block";
    if b.len() < 9 {
        return Err(SHORT.into());
    }
    let (id, flags, mut b) = (
        u64::from_le_bytes(b[..8].try_into().expect("8 bytes")),
        b[8],
        &b[9..],
    );
    let comment = if flags & 8 != 0 {
        Some(section(&mut b, "comment")?)
    } else {
        None
    };
    // The ID hashes the dictionary without its comment (1.1).
    if xxh3_64(&[&[flags & !8], b].concat()) != id {
        return Err(format!("ID {id:016x} is not the hash of the dictionary"));
    }
    if flags >> 4 != 0 {
        return Err(format!("reserved flags set: {flags:#x}"));
    }
    let mut pos = None;
    if flags & 1 != 0 {
        let (p, n) = uvarint(b).ok_or("invalid repeat position")?;
        pos = Some(p);
        b = &b[n..];
    }
    let tables = if flags & 2 != 0 {
        Some(section(&mut b, "tables")?)
    } else {
        None
    };
    let phrases = if flags & 4 != 0 {
        Some(section(&mut b, "phrase book")?)
    } else {
        None
    };
    if b.is_empty() {
        return Err(SHORT.into());
    }
    let content = section_block(b, MAX_DICT_CONTENT).map_err(|e| format!("content: {e}"))?;
    let mut repeat = 1;
    if let Some(p) = pos {
        if p >= content.len() as u64 {
            return Err(format!(
                "repeat position {p} not in the content of {} bytes",
                content.len()
            ));
        }
        repeat = content.len() - p as usize;
    }
    let tables = tables.map_or_else(|| Ok(Tables::default()), parse_tables)?;
    let entries = phrases.map(parse_phrases).transpose()?;
    let comment = match comment {
        Some(c) => {
            let c = section_block(c, MAX_COMMENT).map_err(|e| format!("comment: {e}"))?;
            String::from_utf8(c).map_err(|_| "comment is not valid UTF-8")?
        }
        None => String::new(),
    };
    Ok(RefDict {
        id,
        comment,
        content,
        repeat,
        pos: pos.map(|p| p as usize),
        tables,
        entries,
    })
}

/// Returns the next section of `b`, which follows its size, and moves `b` past it.
fn section<'a>(b: &mut &'a [u8], name: &str) -> Result<&'a [u8], String> {
    let (size, n) = uvarint(b).ok_or_else(|| format!("invalid {name} size"))?;
    if size > (b.len() - n) as u64 {
        return Err(format!("{name} size {size} past the end of the dictionary"));
    }
    let (s, rest) = b[n..].split_at(size as usize);
    *b = rest;
    Ok(s)
}

/// Reads the dictionary tables section `b`, after its size (SPEC_DICT.md 1.3).
fn parse_tables(b: &[u8]) -> Result<Tables, String> {
    let Some((counts, mut b)) = b.split_first_chunk::<5>() else {
        return Err("dictionary tables end before their counts".into());
    };
    for (&n, k) in counts.iter().zip(TABLE_STREAMS) {
        let limit = if k == STREAM_LITERALS { 3 } else { 4 };
        if n > limit {
            return Err(format!(
                "{n} dictionary tables of the {}, above {limit}",
                SIMD_STREAMS[k].name
            ));
        }
    }
    let mut tables = Tables::default();
    for (&n, k) in counts.iter().zip(TABLE_STREAMS) {
        let name = SIMD_STREAMS[k].name;
        for j in 0..n {
            let Some((&mode, rest)) = b.split_first() else {
                return Err(format!(
                    "dictionary tables end before table {j} of the {name}"
                ));
            };
            let mode = mode as usize;
            if mode != MODE_CODE_LENGTHS
                && mode != MODE_CLASS_LENGTHS
                && (mode != MODE_DELTA_LENGTHS || k != STREAM_LITERALS)
            {
                return Err(format!("dictionary table {j} of the {name} in mode {mode}"));
            }
            // Token tables have the layout of type 4 blocks (2.4).
            let (t, size) = read_table(k, mode, rest, true)
                .map_err(|e| format!("dictionary table {j}: {e}"))?;
            tables[k].push((mode, t));
            b = &rest[size..];
        }
    }
    if !b.is_empty() {
        return Err(format!("{} bytes after the dictionary tables", b.len()));
    }
    Ok(tables)
}

/// Decodes the phrase book block `b`, and returns its entries (SPEC_DICT.md 1.4).
fn parse_phrases(b: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    let p = section_block(b, MAX_PHRASE_BOOK).map_err(|e| format!("phrase book: {e}"))?;
    let Some((count, p)) = p.split_first_chunk::<2>() else {
        return Err("phrase book ends before its count".into());
    };
    let count = u16::from_le_bytes(*count) as usize;
    if p.len() < count {
        return Err(format!(
            "phrase book of {count} entries ends before their lengths"
        ));
    }
    let (lens, mut rest) = p.split_at(count);
    let mut entries = Vec::with_capacity(count);
    for (i, &l) in lens.iter().enumerate() {
        let l = l as usize;
        if l > MAX_ENTRY {
            return Err(format!("entry {i} of {l} bytes, above {MAX_ENTRY}"));
        }
        if l > rest.len() {
            return Err(format!("phrase book ends in entry {i}"));
        }
        let (e, r) = rest.split_at(l);
        entries.push(e.to_vec());
        rest = r;
    }
    if !rest.is_empty() {
        return Err(format!(
            "{} bytes after the entries of the phrase book",
            rest.len()
        ));
    }
    Ok(entries)
}

/// Decodes `b`, the block of a comment, phrase book or content, which is of type 0 or 1
/// (SPEC_DICT.md 1.6) and decodes to at most `limit` bytes. The limit is checked first, so a
/// header can't make the decoders allocate more.
fn section_block(b: &[u8], limit: usize) -> Result<Vec<u8>, String> {
    let (typ, mut size, rest) = block_header(b).unwrap_or((0, 0, &[]));
    if typ == 0 && size == 0 {
        // The block holds its bytes as they are.
        size = rest.len();
    }
    if size > limit {
        return Err(format!("block decodes to {size} bytes, above {limit}"));
    }
    match typ {
        0 => decode_block(b),
        1 => decode_simd_block(b),
        _ => Err(format!("block of type {typ}, not 0 or 1")),
    }
}

/// Returns the type and decoded size of the block `src`, which starts with its indicator byte, and
/// the block after its header. Returns None if `src` doesn't start with an indicator byte of 0 and
/// a header varint of at most 32 bits.
fn block_header(src: &[u8]) -> Option<(usize, usize, &[u8])> {
    let [0, rest @ ..] = src else {
        return None;
    };
    let (v, n) = uvarint(rest)?;
    if v >= 1 << 32 {
        return None;
    }
    Some(((v >> 24) as usize, (v & 0xff_ffff) as usize, &rest[n..]))
}

/// Receives the operations of a block from [`walk_block_dict`], in block order. The methods do
/// nothing by default. Positions count from the start of the output of the block, so a copy from
/// the content of the dictionary starts before position 0, at its position minus its offset.
pub trait DictWalker {
    /// Gets each run of literals: its position and length.
    fn literals(&mut self, _pos: usize, _n: usize) {}
    /// Gets each match and repeat of 1 byte or more: its position, length and offset, and whether
    /// it repeats the offset of the operation before.
    fn copy(&mut self, _pos: usize, _len: usize, _offset: usize, _repeat: bool) {}
    /// Gets each entry operation of a block of type 4 or 5: its position and entry number, which
    /// copies nothing if it is not below the count of the phrase book (SPEC_DICT.md 1.4).
    fn entry(&mut self, _pos: usize, _num: usize) {}
    /// Returns the walker of the contents of SIMD blocks, of types 1, 2 and 4, as
    /// [`walk_simd_block`](super::walk_simd_block) reports them. Its modes are those of the
    /// records, so in types 2 and 4 they may select dictionary tables (SPEC_DICT.md 2.3). Its `op`
    /// is not called for entry operations.
    fn simd(&mut self) -> Option<&mut dyn SimdWalker> {
        None
    }
}

struct NoWalker;

impl DictWalker for NoWalker {}

/// A reference decoder of blocks that may use the dictionary `dict`, as specified in
/// SPEC_DICT.md. `src` is the block, including its indicator byte. Blocks of type 0 and 1 decode as
/// with [`decode_block`](super::decode_block) and [`decode_simd_block`], and need no dictionary.
/// The output does not include the content. It is not optimized for speed, but for readability.
pub fn decode_block_dict(src: &[u8], dict: Option<&RefDict>) -> Result<Vec<u8>, String> {
    walk_block_dict(src, dict, &mut NoWalker)
}

/// [`decode_block_dict`], and reports the operations of the block to `w`, of any block type.
pub fn walk_block_dict(
    src: &[u8],
    dict: Option<&RefDict>,
    w: &mut dyn DictWalker,
) -> Result<Vec<u8>, String> {
    let Some((typ, size, rest)) = block_header(src).filter(|&(typ, ..)| typ != 0) else {
        return decode_type0(src, w);
    };
    if typ == 1 {
        return decode_simd(src, false, w, None);
    }
    if typ > 5 {
        return Err(format!("reserved block type {typ}"));
    }
    let Some(d) = dict else {
        return Err(format!("block of type {typ} without a dictionary"));
    };
    if typ >= 4 && d.entries.is_none() {
        return Err(format!(
            "block of type {typ} with a dictionary that has no phrase book"
        ));
    }
    if size == 0 {
        return Err(format!("block of type {typ} with decoded size 0"));
    }
    if d.content.len() + size > MAX_BLOCK_SIZE {
        return Err(format!(
            "content of {} bytes plus decoded size {size} above 8 MiB",
            d.content.len()
        ));
    }
    if typ == 2 || typ == 4 {
        return decode_simd(src, false, w, Some(d));
    }
    if size < rest.len() {
        return Err(format!(
            "block of {} bytes larger than its decoded size {size}",
            rest.len()
        ));
    }
    decode_minlz(rest, size, Some(d), typ == 5, w)
}
