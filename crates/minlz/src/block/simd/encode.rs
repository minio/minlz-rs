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

//! The SIMD block encoder, a port of Go's `encode-simd.go`. The parsers (`parse_*.rs`) emit
//! operations, which are coded a chunk at a time, then [`Encoder::finish`] codes the literals and
//! writes the block.
//!
//! Go's assembly parsers parse as its Go parsers, so only those are ported.

use std::cell::Cell;
use std::marker::PhantomData;

use super::align::Aligner;
use super::opts::{
    BACK_REFS, ENTROPY_LIMIT, EntLimit, MAX_OPS, MIN_MATCH, MIN_REP_LESS, SPLIT, SPLIT_BELOW,
};
use super::parse_ultra;
use super::{
    BLOCK_TYPE, CLASS_LENS, CODE_BYTES, CODE_LENS, CURRENT, DELTA, DELTA_LENS, ENT_CODE, ENT_TOKS,
    ESC, LAYOUTS, LITS, LL, MAX_CHUNKS, MAX_LEN, MAX_LIT_BLOCKS, MIN_SAVING, OFFC, STORED, TOK,
    TOK4_LAYOUT,
};
use crate::block::format::{put_uvarint, put_uvarint_at};
use crate::block::load_store::{load8, load64};
use crate::block::{Sink, encode_l3};
use crate::dict::encode::{
    B_BALANCED_SIMD, B_CLASSES, B_FASTEST_SIMD, B_LONG, B_SHORT, BETTER_GO, BLOCK_GO, FAST_GO,
    SIMD_BETTER_64K, SIMD_BLOCK_64K, SIMD_FAST_64K, Setup, b_class_of, b_run, setup_for,
};
use crate::dict::{DictTables, PhraseChains, SIMD_DICT_BLOCK_TYPE, SIMD_PHRASE_BLOCK_TYPE};
use crate::{Dict, EncodeOptions, Level, pivco};

/// Go's `LevelSuperFastSIMD` and the other int levels of [`encode_block_simd`].
pub(crate) const LEVEL_SUPER_FAST: i32 = 4;
pub(crate) const LEVEL_FASTEST: i32 = 5;
pub(crate) const LEVEL_BALANCED: i32 = 6;
pub(crate) const LEVEL_SMALLEST: i32 = 7;
pub(crate) const LEVEL_ULTRA: i32 = 9;
/// Go's `LevelSIMDDelta`, the flag of delta literals.
pub(crate) const LEVEL_DELTA: i32 = 256;

/// The chunk limit value of the header flags, and CHUNK_OPS the operations of its chunks. With
/// big_chunks, chunks have 2*CHUNK_OPS-1 operations, chunk limit BIG_CHUNK_LIMIT: the streams fill
/// twice, see end_chunk. With small_chunks, chunks have SMALL_CHUNK_OPS, chunk limit
/// SMALL_CHUNK_LIMIT: their tokens start at CHUNK_OPS-SMALL_CHUNK_OPS, so the parsers see the
/// streams full where they end.
const CHUNK_LIMIT: u8 = 5;
pub(super) const CHUNK_OPS: usize = 1024 << CHUNK_LIMIT;
const BIG_CHUNK_LIMIT: u8 = 6;
const SMALL_CHUNK_LIMIT: u8 = 4;
const SMALL_CHUNK_OPS: usize = 1024 << SMALL_CHUNK_LIMIT;
/// A power of 2 that holds the raw offset bits of a chunk, at most 20 per operation.
const RAW_SIZE: usize = 1 << 17;
/// The longest literal run or match of an operation, with an escape.
pub(crate) const MAX_LONG: usize = MAX_LEN + 1 + 255;
/// Estimates the overhead of a pivco block.
pub(super) const BLOCK_BITS: usize = 32 * 8;
/// The overhead SuperFast and Fastest assume. They store more small streams,
/// which encodes ~5% faster at 4 KB and costs at most 0.2% size.
const FAST_BLOCK_BITS: usize = 40 * 8;
/// The fewest values that, at one bit each, code smaller than stored.
const MIN_CODED: usize = BLOCK_BITS / 7 + 1;
/// The size of the largest chunk record: flags, 5 sizes and 4 tables, with a token table of a
/// block with entries.
const RECORD_MAX: usize = 1 + 5 * 3 + ENT_TOKS / 2 + 17 + 88 + 128;
/// The size of the token class lengths of blocks with entries (`SPEC_DICT.md` 2.4).
const ENT_CLASS_BYTES: usize = 15;
/// Added to the cost of a new table, since every table costs decode time.
pub(super) const TABLE_BITS: usize = 64 * 8;
/// The step of the literal block splits of LevelSmallestSIMD.
const LIT_SEG: usize = 8192;

/// The size of the class lengths of each layout.
const CLASS_BYTES: [usize; 6] = [11, 6, 12, 8, 7, 5];

/// log2 of the alphabet size of each stream, in 1/256 bits, rounded up: Go's
/// `math.Ceil(256 * math.Log2(float64(2*n)))` of [`CODE_BYTES`].
const MAX_ENTROPY: [usize; LITS + 1] = [1815, 1303, 1910, 2048, 2048];
/// MAX_ENTROPY of the tokens of blocks with entries, ENT_TOKS of them.
const ENT_MAX_ENTROPY: usize = 1957;

/// log2(1+i/256) in 1/256 units, as Go's `math.Round(256 * math.Log2(1+float64(i)/256))`.
#[rustfmt::skip]
static LOG2_FRAC: [u8; 256] = [
    0, 1, 3, 4, 6, 7, 9, 10, 11, 13, 14, 16, 17, 18, 20, 21,
    22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41, 42,
    44, 45, 46, 47, 49, 50, 51, 52, 54, 55, 56, 57, 59, 60, 61, 62,
    63, 65, 66, 67, 68, 69, 71, 72, 73, 74, 75, 77, 78, 79, 80, 81,
    82, 84, 85, 86, 87, 88, 89, 90, 92, 93, 94, 95, 96, 97, 98, 99,
    100, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 116, 117,
    118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133,
    134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149,
    150, 151, 152, 153, 154, 155, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164,
    165, 166, 167, 168, 169, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 178,
    179, 180, 181, 182, 183, 184, 185, 185, 186, 187, 188, 189, 190, 191, 192, 192,
    193, 194, 195, 196, 197, 198, 198, 199, 200, 201, 202, 203, 203, 204, 205, 206,
    207, 208, 208, 209, 210, 211, 212, 212, 213, 214, 215, 216, 216, 217, 218, 219,
    220, 220, 221, 222, 223, 224, 224, 225, 226, 227, 228, 228, 229, 230, 231, 231,
    232, 233, 234, 234, 235, 236, 237, 238, 238, 239, 240, 241, 241, 242, 243, 244,
    244, 245, 246, 247, 247, 248, 249, 249, 250, 251, 252, 252, 253, 254, 255, 255,
];

/// Go's test knobs, which are false outside tests.
#[derive(Clone, Copy, Default)]
pub(crate) struct Knobs {
    /// `simdNoOverlap` sets no_overlap, without budget. LevelSuperFastSIMD has it with budget,
    /// except with delta literals: the no-overlap flag raises their references, so a chunk can't
    /// drop it.
    pub(crate) no_overlap: bool,
    /// `simdSplitCost` makes LevelSmallestSIMD price the splits of no_overlap.
    pub(crate) split_cost: bool,
    /// `simdLongRuns` makes the parsers continue matches longer than 64 bytes at offsets below 32
    /// at a multiple of the offset, as LevelSmallestSIMD does, instead of in operations of 32 bytes.
    pub(crate) long_runs: bool,
}

/// A table with its code lengths and its serialized form.
#[derive(Clone)]
pub(super) struct Table {
    t: pivco::Table,
    lens: [u8; 256],
    /// CODE_LENS, CLASS_LENS or DELTA_LENS.
    mode: usize,
    pub(super) n: usize,
    b: [u8; 128],
}

impl Default for Table {
    fn default() -> Self {
        Table {
            t: pivco::Table::default(),
            lens: [0; 256],
            mode: 0,
            n: 0,
            b: [0; 128],
        }
    }
}

/// What put codes with.
pub(super) struct Coder {
    pv: pivco::Encoder,
    cur: Box<[Table; LITS + 1]>,
    have: [bool; LITS + 1],
    tmp: Box<[Table; 2]>,
    pub(super) hist: Box<[u64; 256]>,
    sample: Box<[u8; 4096]>,
    /// Shapes new code lengths with shape_tables, made when first used.
    shaper: Option<Box<pivco::Shaper>>,
}

/// The literal block splits: cuts, and for LevelSmallestSIMD the segment histograms and the
/// dynamic program.
#[derive(Default)]
struct LitSplit {
    cuts: Vec<usize>,
    dp: Vec<usize>,
    segs: Vec<[u32; 256]>,
}

/// The state of an [`Encoder`] that outlives a block, which Go pools with its encoder: the
/// streams of the current chunk, the buffers and the tables.
pub(super) struct Scratch {
    // The fast paths mask their indexes, so the compiler drops the bounds checks.
    tok: Box<[u8; CHUNK_OPS]>,
    ll: Box<[u8; CHUNK_OPS]>,
    offc: Box<[u8; CHUNK_OPS]>,
    esc: Box<[u8; 2 * CHUNK_OPS]>,
    /// Room for a 4 byte store at any index below RAW_SIZE.
    raw: Box<[u8; RAW_SIZE + 3]>,
    /// The literals of the block, then, with plain and delta literals, the delta literals.
    buf: Vec<u8>,
    /// The literal positions where plain and delta literals take turns, starting with plain.
    /// finish adds the end of the literals: then it holds the end of each run.
    switches: Vec<usize>,
    lit_recs: Vec<u8>,
    chunk_recs: Vec<u8>,
    /// The offsets in chunk_recs of the token tables that the block set while it had no entries,
    /// shifted left by one, with bit 0 set for class lengths. They have the form of blocks
    /// without entries, which the first chunk with entries expands (see end_chunk).
    tok_tabs: Vec<usize>,
    split: LitSplit,
    pub(super) c: Coder,
    /// The first fill of the streams of a big chunk (big_chunks), made when first used.
    spill: Option<Box<Spill>>,
}

/// A big chunk (big_chunks): the streams of its first fill, and at its end the second after them.
/// Go's `simdSpill`.
struct Spill {
    tok: Box<[u8; 2 * CHUNK_OPS]>,
    ll: Box<[u8; 2 * CHUNK_OPS]>,
    offc: Box<[u8; 2 * CHUNK_OPS]>,
    esc: Box<[u8; 4 * CHUNK_OPS]>,
    raw: Box<[u8; 2 * RAW_SIZE]>,
    n_ll: usize,
    n_offc: usize,
    n_esc: usize,
    n_raw: usize,
}

impl Scratch {
    pub(super) fn new() -> Box<Self> {
        Box::new(Scratch {
            tok: zeroed(),
            ll: zeroed(),
            offc: zeroed(),
            esc: zeroed(),
            raw: zeroed(),
            buf: Vec::new(),
            switches: Vec::new(),
            lit_recs: Vec::new(),
            chunk_recs: Vec::new(),
            tok_tabs: Vec::new(),
            split: LitSplit::default(),
            spill: None,
            c: Coder {
                pv: pivco::Encoder::default(),
                cur: zeroed(),
                have: [false; LITS + 1],
                tmp: zeroed(),
                hist: zeroed(),
                sample: zeroed(),
                shaper: None,
            },
        })
    }
}

impl Spill {
    fn new() -> Box<Self> {
        Box::new(Spill {
            tok: zeroed(),
            ll: zeroed(),
            offc: zeroed(),
            esc: zeroed(),
            raw: zeroed(),
            n_ll: 0,
            n_offc: 0,
            n_esc: 0,
            n_raw: 0,
        })
    }
}

/// Copies more to buf after its n bytes, and returns them all.
fn join<'b>(buf: &'b mut [u8], n: usize, more: &[u8]) -> &'b [u8] {
    buf[n..n + more.len()].copy_from_slice(more);
    &buf[..n + more.len()]
}

/// Allocates `[T::default(); N]` on the heap: `Box::new` builds it on the stack first, and the
/// streams and tables would overflow a small thread stack.
fn zeroed<T: Clone + Default, const N: usize>() -> Box<[T; N]> {
    match vec![T::default(); N].into_boxed_slice().try_into() {
        Ok(b) => b,
        Err(_) => unreachable!("the vector has N elements"),
    }
}

/// The block being written to dst, Go's `e.out`, and `limit`, the largest size of the encoded
/// block. Go's appends would grow a slice beyond dst; these fail the block instead.
struct Out<'a> {
    b: &'a mut [u8],
    n: usize,
    limit: isize,
}

impl Out<'_> {
    fn room(&self) -> usize {
        self.b.len() - self.n
    }

    /// Reports whether the block, with extra more bytes, is within the limit.
    fn fits(&self, extra: usize) -> bool {
        (self.n + extra) as isize <= self.limit
    }

    fn append(&mut self, v: &[u8]) {
        match self.b.get_mut(self.n..self.n + v.len()) {
            Some(d) => {
                d.copy_from_slice(v);
                self.n += v.len();
            }
            None => self.limit = -1,
        }
    }

    fn append_uvarint(&mut self, v: u64) {
        let mut b = [0u8; 10];
        let n = put_uvarint_at(&mut b, v);
        self.append(&b[..n]);
    }

    /// Appends the reverse varint of v.
    fn append_rvarint(&mut self, v: u64) {
        let mut b = [0u8; 10];
        let n = put_uvarint_at(&mut b, v);
        b[..n].reverse();
        self.append(&b[..n]);
    }
}

/// Builds SIMD blocks, Go's `simdEncoder`. Parsers emit operations, which are coded a chunk at a
/// time, then finish codes the literals and writes the block. Sk gets what it does (see [`Sink`]).
pub(crate) struct Encoder<'a, Sk = ()> {
    // Go's simdStreams: the stream sizes of the current chunk and the parser state.
    n_tok: usize,
    n_ll: usize,
    n_offc: usize,
    n_esc: usize,
    n_raw: usize,
    n_lits: usize,
    nacc: usize,
    acc: u64,
    pub(super) pos: usize,
    pub(super) rep: usize,
    /// A match of up to 32 bytes overlaps its output, so the chunk can't have the no-overlap
    /// flag. The flag keeps the offsets of longer matches, which are at least 32.
    overlap: bool,

    pub(super) s: Box<Scratch>,
    src: &'a [u8],
    chunks: usize,
    /// The literals after the last operation, which finish adds to the literals once the block
    /// can fit.
    tail: &'a [u8],
    /// Where the delta literals start in s.buf, the plain ones at 0. With delta literals only,
    /// they are the same.
    dlits: usize,
    /// op_lits ends the literals of the operations, and chunk_lits starts those of the current chunk.
    op_lits: usize,
    chunk_lits: usize,
    /// Chooses the literal block splits by size.
    split_lits: bool,
    /// free_tables costs new tables only their size, without TABLE_BITS: LevelUltraSIMD doesn't
    /// trade size for decode time. The fallback parse of LevelUltraSIMD has it too.
    pub(super) free_tables: bool,
    /// ultra_long makes LevelUltraSIMD parse without short matches, see parse_simd.
    pub(super) ultra_long: bool,
    /// When set, makes put build one table at most: code lengths for at least fast_code values,
    /// else class lengths. Building tables dominates the encoding of small blocks.
    fast_code: usize,
    /// When set, makes put store a literal block unless coding it saves more than
    /// 1/(1<<lit_save) of its size, on top of the cost of its table. Literals that hardly
    /// compress take the longest to decode for the least gain, and stored literals are read in
    /// place.
    lit_save: u32,
    /// Delta literals must save 1/delta_div of a chunk; 0 disables them, -1 uses only them.
    pub(super) delta_div: isize,
    /// no_overlap splits the matches of up to 32 bytes that overlap their output, so every chunk
    /// has the no-overlap flag. Longer matches have offsets of at least 32, which the flag allows.
    /// With budget, a chunk stops splitting once that cost it more than split_budget, and
    /// overlaps. split_cost is what splitting cost the chunk: operations and offsets, against
    /// operations of 32 bytes.
    pub(super) no_overlap: bool,
    pub(super) budget: bool,
    split_cost: isize,
    /// Where the current chunk starts.
    pub(super) chunk_pos: usize,
    /// Set when a delta literal of the chunk references an offset that the no-overlap flag would
    /// raise.
    delta_short: bool,
    out: Out<'a>,
    pub(crate) knobs: Knobs,
    /// The dictionary of a block of type 2 or 4, or None. src then starts with its content, and
    /// the block, at pos when it starts, follows it (`SPEC_DICT.md` 2.1).
    pub(super) dict: Option<&'a Dict>,
    /// The index of the phrase book of dict that Smallest and Ultra take entries from, if any.
    pub(super) chains: Option<PhraseChains<'a>>,
    /// keys makes the levels below Smallest look for entries of the phrase book of dict, in the
    /// tables keyed as their match tables, where Go's default `phraseKeys` say.
    keys: bool,
    /// The entries of the block, which make it of type 4.
    ents: usize,
    sink: PhantomData<Sk>,
    /// The options of the block. reset sets what they ask for below, so encoders that tests set
    /// up parse without them.
    pub(super) opts: EncodeOptions,
    /// Literal runs and matches of 33 to 32+split_len bytes take operations of 32 bytes
    /// (split_long).
    split_len: usize,
    /// The limits of coded streams (entropy_limit).
    ent: EntLimit,
    /// The longest literal run or match of an operation (max_length), MAX_LONG without it.
    pub(super) max_op: usize,
    /// Set without delta literals and splits: fast and put_entry_lits take operations then.
    pub(super) fast_ok: bool,
    /// The largest offset of a match (limit_back_ref).
    pub(super) back_ref: usize,
    /// The shortest match the parsers take (min_match), and min_rep the shortest at the repeat
    /// offset.
    pub(super) min_match: usize,
    pub(super) min_rep: usize,
    /// Set with min_match(1): see too_short.
    pub(super) min_near: bool,
    /// Set if an option the parsers check applies: back_ref, min_match, near_align, no_overlap,
    /// split_long or max_length. The parsers then take their instances with the checks, as the
    /// checks cost the others 2-3% even behind one flag.
    pub(super) parse_opts: bool,
    /// The offset below which matches that overlap their output are split (no_overlap).
    /// no_overlap is set when it is at least 32.
    pub(super) split_below: usize,
    /// n_tok less the operations of the chunk: tok_start, or 1-CHUNK_OPS in the second fill of a
    /// big chunk.
    tok0: isize,
    /// Where the tokens of a chunk start: CHUNK_OPS-SMALL_CHUNK_OPS with small_chunks, else 0.
    tok_start: usize,
    /// Moves near matches that stall the decoder, with near_align.
    pub(super) align: Aligner,
}

/// The parsers of the levels below Smallest, which take the tables of a dictionary's setup.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Parser {
    Fast,
    Block,
    Better,
}

thread_local! {
    /// Go's `simdEncoders` pool.
    static ENCODERS: Cell<Option<Box<Scratch>>> = const { Cell::new(None) };
}

/// Encodes src to dst as a SIMD block without its indicator byte, with the options opts, and
/// returns its size. It returns 0 if the block would not save the level's minimum, and at least
/// [`MIN_SAVING`] bytes. Port of Go's `encodeBlockSIMD`.
pub(crate) fn encode_block_simd(
    dst: &mut [u8],
    src: &[u8],
    level: i32,
    opts: &EncodeOptions,
) -> usize {
    // No block this small saves MIN_SAVING bytes, and the parsers load 8 bytes at 1.
    if src.len() <= MIN_SAVING {
        return 0;
    }
    encode_block_simd_dict::<()>(dst, src, level, None, opts)
}

/// Encodes buf as [`encode_block_simd`] does src, as a block of type 2 that uses d, or of type 1
/// without d. With d, buf is the content of d followed by the block, which must have more than
/// [`MIN_SAVING`] bytes. Sk gets what the encoder does (see [`Sink`]). opts are the options of the
/// block, which must be in range. Go's `encodeBlockSIMDDict`.
pub(crate) fn encode_block_simd_dict<Sk: Sink>(
    dst: &mut [u8],
    buf: &[u8],
    level: i32,
    d: Option<&Dict>,
    opts: &EncodeOptions,
) -> usize {
    let s = ENCODERS.take().unwrap_or_else(Scratch::new);
    // Ultra's sampling and fallback parse: with only literals there is nothing to parse.
    let (s, n) = if level == LEVEL_ULTRA && !opts.lit_only {
        parse_ultra::encode::<Sk>(dst, buf, d, s, opts)
    } else {
        let mut e = Encoder::<Sk>::with_scratch(dst, s);
        (e.dict, e.opts, e.free_tables) = (d, *opts, level == LEVEL_ULTRA);
        e.parse(buf, level);
        let n = e.finish();
        (e.s, n)
    };
    ENCODERS.set(Some(s));
    n
}

/// Returns how many bytes match at src[a..] and src[b..], like `match_len`.
///
/// # Safety
/// `b < a <= src.len()` must hold.
#[inline(always)]
pub(crate) unsafe fn match_at(src: &[u8], a: usize, b: usize) -> usize {
    debug_assert!(b < a && a <= src.len());
    let mut n = 0;
    while a + n + 8 <= src.len() {
        // SAFETY: b < a.
        let diff = unsafe { load64(src, a + n) ^ load64(src, b + n) };
        if diff != 0 {
            return n + (diff.trailing_zeros() >> 3) as usize;
        }
        n += 8;
    }
    // SAFETY: as above.
    while a + n < src.len() && unsafe { load8(src, a + n) == load8(src, b + n) } {
        n += 1;
    }
    n
}

/// Returns how many bytes match before src[a] and src[b], at most max: the back-extension of
/// the parsers, in a form that keeps LLVM from deriving an induction variable for every value
/// used after it.
///
/// # Safety
/// `max <= b < a <= src.len()` must hold.
#[inline(always)]
pub(super) unsafe fn match_back(src: &[u8], a: usize, b: usize, max: usize) -> usize {
    debug_assert!(max <= b && b < a && a <= src.len());
    let mut n = 0;
    // SAFETY: b - n - 1 < a - n - 1 < a, and n < max <= b.
    while n < max && unsafe { load8(src, a - n - 1) == load8(src, b - n - 1) } {
        n += 1;
    }
    n
}

/// The [`Level`] of Go's int SIMD level.
pub(super) fn level_of(level: i32) -> Level {
    Level::try_from(level).expect("a SIMD level")
}

/// split_budget returns the split cost a chunk of n operations allows with budget.
/// Data of short runs can otherwise take several times the operations, and fill more chunks than
/// a block has. Few chunks of real data reach it.
fn split_budget(n: usize) -> isize {
    (64 + n / 32) as isize
}

impl<'a, Sk: Sink> Encoder<'a, Sk> {
    /// An encoder that writes to out, as Go's `&simdEncoder{out: out[:0:len(out)]}`, with the
    /// state s.
    pub(super) fn with_scratch(out: &'a mut [u8], s: Box<Scratch>) -> Self {
        Encoder {
            n_tok: 0,
            n_ll: 0,
            n_offc: 0,
            n_esc: 0,
            n_raw: 0,
            n_lits: 0,
            nacc: 0,
            acc: 0,
            pos: 0,
            rep: 1,
            overlap: false,
            s,
            src: &[],
            chunks: 0,
            tail: &[],
            dlits: 0,
            op_lits: 0,
            chunk_lits: 0,
            split_lits: false,
            free_tables: false,
            ultra_long: false,
            fast_code: 0,
            lit_save: 0,
            delta_div: 0,
            no_overlap: false,
            budget: false,
            split_cost: 0,
            chunk_pos: 0,
            delta_short: false,
            out: Out {
                b: out,
                n: 0,
                limit: 0,
            },
            knobs: Knobs::default(),
            dict: None,
            chains: None,
            keys: false,
            ents: 0,
            sink: PhantomData,
            opts: EncodeOptions::new(),
            split_len: SPLIT[0],
            ent: ENTROPY_LIMIT[0],
            max_op: MAX_OPS[0],
            fast_ok: true,
            back_ref: BACK_REFS[0],
            min_match: MIN_MATCH[0],
            min_rep: 0,
            min_near: false,
            parse_opts: false,
            split_below: SPLIT_BELOW[0],
            tok0: 0,
            tok_start: 0,
            align: Aligner::default(),
        }
    }

    /// parse codes the operations of src, which starts with the content of self.dict, if any. The
    /// block must have more than MIN_SAVING bytes: the parsers' loads are unchecked. The tables of
    /// 16 bit positions, for src of up to 64 KB, hold the positions of the content too.
    pub(crate) fn parse(&mut self, src: &'a [u8], level: i32) {
        // The block size sets what it must save.
        let n = src.len() - self.dict.map_or(0, Dict::content_size);
        assert!(n > MIN_SAVING);
        let delta = if level & LEVEL_DELTA != 0 { -1 } else { 0 };
        // Smallest and Ultra try delta literals per chunk, unless the options say no.
        let auto_delta = if self.opts.no_delta { 0 } else { 256 };
        self.split_lits = level == LEVEL_SMALLEST || level == LEVEL_ULTRA;
        (self.chains, self.keys) = (None, false);
        if let Some(p) = self.dict.and_then(Dict::phrases) {
            if self.split_lits {
                self.chains = Some(p.chains());
            } else {
                self.keys = level & !LEVEL_DELTA <= LEVEL_BALANCED;
            }
        }
        (self.fast_code, self.lit_save) = (0, 0);
        if self.opts.lit_only {
            self.literals_only(src, level, n);
            return;
        }
        // no_overlap splits every match below its offset that overlaps, whatever the operations
        // cost.
        let no_overlap = self.opts.no_overlap;
        self.no_overlap = self.knobs.no_overlap || SPLIT_BELOW[no_overlap as usize] >= MAX_LEN;
        self.budget = false;
        // After the content of a dictionary, at pos > 0, the tables come from the dictionary.
        // With a phrase book, the levels below Smallest take the parsers that look for entries,
        // also without content.
        let dict = self.dict.filter(|d| d.content_size() > 0);
        let book = self.dict.filter(|_| self.keys);
        match level & !LEVEL_DELTA {
            LEVEL_SUPER_FAST => {
                (self.fast_code, self.lit_save) = (1, 4);
                // Without the option, it splits the matches below 32 that overlap while a chunk's
                // budget lasts. Not with delta literals: the no-overlap flag raises their
                // references, so a chunk can't drop it at the budget.
                if delta == 0 && no_overlap == 0 {
                    (self.no_overlap, self.budget) = (true, !self.knobs.no_overlap);
                }
                self.reset(src, delta, n >> 3);
                match (book, dict) {
                    (Some(d), _) => self.parse_phrases(d, src, level, Parser::Fast),
                    (_, Some(d)) => self.parse_dict(d, src, level, Parser::Fast),
                    _ if src.len() <= 64 << 10 => self.encode_fast_block_64k(src),
                    _ => self.encode_fast_block(src),
                }
            }
            LEVEL_FASTEST => {
                (self.fast_code, self.lit_save) = (4096, 5);
                self.reset(src, delta, n >> 5);
                match (book, dict) {
                    (Some(d), _) => self.parse_phrases(d, src, level, Parser::Block),
                    (_, Some(d)) => self.parse_dict(d, src, level, Parser::Block),
                    _ if src.len() <= 64 << 10 => self.encode_block_64k(src),
                    _ => self.encode_block(src),
                }
            }
            LEVEL_BALANCED => {
                self.reset(src, delta, n >> 5);
                match (book, dict) {
                    (Some(d), _) => self.parse_phrases(d, src, level, Parser::Better),
                    (_, Some(d)) => self.parse_dict(d, src, level, Parser::Better),
                    _ if src.len() <= 64 << 10 => self.encode_block_better_64k(src),
                    _ => self.encode_block_better(src),
                }
            }
            LEVEL_ULTRA => {
                self.reset(src, auto_delta, 0);
                self.encode_block_ultra(src);
            }
            _ => {
                self.reset(src, auto_delta, 0);
                match dict {
                    Some(d) => {
                        let setup = setup_for(level_of(level), n);
                        encode_l3::best_run(d, setup, src, |l, s| {
                            self.parse_best(src, l, s);
                            0
                        });
                    }
                    None => self.encode_block_best(src),
                }
            }
        }
        if self.n_tok as isize > self.tok0 {
            self.end_chunk();
        }
        debug_assert_eq!(self.pos, src.len(), "operations do not cover the block");
    }

    /// Parses src, which starts with the content of d, with parser k, whose tables hold the
    /// content as the setup of level says. Go's `parseDict`, without its assembly parsers.
    fn parse_dict(&mut self, d: &'a Dict, src: &'a [u8], level: i32, k: Parser) {
        let setup = setup_for(level_of(level), src.len() - self.pos);
        if setup == Setup::B {
            self.parse_dict_b(d, src, k);
            return;
        }
        let small = src.len() <= 64 << 10;
        let c = match (k, small) {
            (Parser::Fast, true) => SIMD_FAST_64K,
            (Parser::Fast, false) => FAST_GO,
            (Parser::Block, true) => SIMD_BLOCK_64K,
            (Parser::Block, false) => BLOCK_GO,
            (Parser::Better, true) => SIMD_BETTER_64K,
            (Parser::Better, false) => BETTER_GO,
        };
        d.dict_run(c, setup, src, self.pos, |w| {
            match (k, small) {
                (Parser::Fast, true) => self.parse_fast(src, w.u16::<{ 1 << 13 }>()),
                (Parser::Fast, false) => self.parse_fast(src, w.u32::<{ 1 << 13 }>()),
                (Parser::Block, true) => self.parse_block(src, w.u16::<{ 1 << 14 }>()),
                (Parser::Block, false) => self.parse_block(src, w.u32::<{ 1 << 15 }>()),
                (Parser::Better, true) => {
                    let (l, s) = w.u16x2::<{ 1 << 16 }, { 1 << 13 }>();
                    self.parse_better::<_, _, _, true>(src, l, s);
                }
                (Parser::Better, false) => {
                    let (l, s) = w.u32x2::<{ 1 << 17 }, { 1 << 14 }>();
                    self.parse_better::<_, _, _, true>(src, l, s);
                }
            }
            0
        });
    }

    /// Parses src, which starts with the content of d, with setup B, at LevelFastestSIMD or
    /// LevelBalancedSIMD. With keys, the parsers take entries of the phrase book of d. Go's
    /// `parseDictB`.
    pub(super) fn parse_dict_b(&mut self, d: &'a Dict, src: &'a [u8], k: Parser) {
        let c = b_class_of(src.len() - self.pos);
        let dt = d.b_content(B_LONG);
        let book = d.phrases().filter(|_| self.keys);
        match k {
            Parser::Block => {
                let cl = &B_CLASSES[B_FASTEST_SIMD][c];
                b_run(B_FASTEST_SIMD, c, |t| {
                    match book {
                        Some(p) => {
                            let pt = p.key_tab(cl.hash, cl.bits[0]);
                            self.parse_block_phrases(src, t, Some(dt), cl, pt);
                        }
                        None => self.parse_block_b(src, t, dt, cl),
                    }
                    0
                })
            }
            Parser::Better => {
                let (dts, cl) = (d.b_content(B_SHORT), &B_CLASSES[B_BALANCED_SIMD][c]);
                b_run(B_BALANCED_SIMD, c, |t| {
                    let (l, s) = t.split_at_mut(1 << cl.bits[0]);
                    match book {
                        Some(p) => {
                            let pts = [p.key_tab(cl.hash, cl.bits[0]), p.key_tab(4, cl.bits[1])];
                            self.parse_better_phrases(src, l, s, Some([dt, dts]), cl, pts);
                        }
                        None => self.parse_better_b(src, l, s, dt, dts, cl),
                    }
                    0
                })
            }
            Parser::Fast => unreachable!("LevelSuperFastSIMD has no setup B"),
        };
    }

    /// reset starts a block for src, which must save at least save bytes. delta_div is as
    /// self.delta_div. With self.dict, the block starts after the content, with the repeat
    /// offset of the dictionary.
    pub(super) fn reset(&mut self, src: &'a [u8], delta_div: isize, save: usize) {
        let (s0, rep, typ) = match self.dict {
            Some(d) => (d.content_size(), d.repeat(), SIMD_DICT_BLOCK_TYPE as u64),
            None => (0, 1, BLOCK_TYPE),
        };
        let n = src.len() - s0;
        let size = if delta_div > 0 { 2 * n } else { n };
        let s = &mut *self.s;
        if s.buf.len() < size {
            s.buf.resize(size, 0);
        }
        self.dlits = if delta_div > 0 { n } else { 0 };
        self.out.n = 0;
        self.out.limit = n as isize - MIN_SAVING.max(save) as isize;
        self.out.append_uvarint(typ << 24 | n as u64);
        let o = self.opts;
        // Literals only have no chunks.
        let (limit, tok_start) = if o.lit_only {
            (CHUNK_LIMIT, 0)
        } else if o.big_chunks {
            (BIG_CHUNK_LIMIT, 0)
        } else if o.small_chunks {
            (SMALL_CHUNK_LIMIT, CHUNK_OPS - SMALL_CHUNK_OPS)
        } else {
            (CHUNK_LIMIT, 0)
        };
        self.out.append(&[limit]);
        (self.tok_start, self.tok0) = (tok_start, tok_start as isize);
        // Operations are fewer than n/2, so this bounds the chunks and literal blocks.
        // Each chunk can switch between plain and delta literals, which starts a literal block.
        let chunks = n / 2 / CHUNK_OPS + 2;
        let parts = n / pivco::MAX_BLOCK_SIZE + chunks + 2;
        s.chunk_recs.clear();
        s.chunk_recs.reserve(chunks * RECORD_MAX);
        s.tok_tabs.clear();
        s.switches.clear();
        s.switches.reserve(chunks + 2);
        s.lit_recs.clear();
        s.lit_recs.reserve(parts * (3 + 128));
        (self.n_tok, self.n_ll, self.n_offc, self.n_esc) = (tok_start, 0, 0, 0);
        (self.n_raw, self.n_lits, self.chunks, self.ents) = (0, 0, 0, 0);
        (self.op_lits, self.chunk_lits) = (0, 0);
        (self.acc, self.nacc, self.overlap, self.delta_short) = (0, 0, false, false);
        (self.split_cost, self.chunk_pos) = (0, s0);
        (self.src, self.tail, self.pos, self.rep) = (src, &[], s0, rep);
        self.delta_div = delta_div;
        s.c.have = [false; LITS + 1];
        (self.split_len, self.ent) = (
            SPLIT[o.split_long as usize],
            ENTROPY_LIMIT[o.entropy as usize],
        );
        self.back_ref = BACK_REFS[o.back_ref as usize];
        self.min_match = MIN_MATCH[o.min_match as usize];
        self.min_rep = self.min_match.saturating_sub(MIN_REP_LESS);
        self.min_near = o.min_match == 1;
        self.parse_opts = o.back_ref != 0
            || o.min_match != 0
            || o.near_align
            || o.split_long != 0
            || o.max_len != 0
            || o.no_overlap != 0;
        self.max_op = MAX_OPS[o.max_len as usize];
        self.fast_ok = delta_div == 0 && self.split_len == 0 && self.max_op == MAX_LONG;
        self.align
            .reset(self.back_ref, self.min_match, self.min_near);
        self.split_below = SPLIT_BELOW[o.no_overlap as usize];
        if self.no_overlap {
            self.split_below = self.split_below.max(MAX_LEN);
        }
    }

    /// Makes the block of src only literals (literals_only): with no operations, they all follow
    /// the last one. The level sets how the literals are coded and what the block must save, as
    /// for its parsers. n is the size the saving is of. Go's `literalsOnly`.
    fn literals_only(&mut self, src: &'a [u8], level: i32, n: usize) {
        let mut save = n >> 5;
        match level & !LEVEL_DELTA {
            LEVEL_SUPER_FAST => (self.fast_code, self.lit_save, save) = (1, 4, n >> 3),
            LEVEL_FASTEST => (self.fast_code, self.lit_save) = (4096, 5),
            LEVEL_SMALLEST | LEVEL_ULTRA => save = 0,
            _ => {}
        }
        self.reset(src, 0, save);
        self.emit_literals(&src[self.pos..]);
    }

    /// Adds the literals after the last operation.
    pub(super) fn emit_literals(&mut self, lits: &'a [u8]) {
        self.tail = lits;
        self.pos += lits.len();
    }

    // The parsers add the common operations with fast, put_offset, put_bits, put_lits and
    // put_match, which must stay inlined to save the calls, and leave the others to the emitters.

    /// fast reports whether the plain literals src[from..base], and a match at offset that ends
    /// at s, fit put_lits and put_match. Delta literals and splits are rare, so they are left to
    /// the emitters. O is as one_op's.
    #[inline(always)]
    pub(super) fn fast<const O: bool>(
        &self,
        src: &[u8],
        from: usize,
        base: usize,
        s: usize,
        offset: usize,
    ) -> bool {
        self.fast_ok
            && base - from <= MAX_LONG
            && src.len() - from >= MAX_LEN
            && self.one_op::<O>(offset, s - base)
    }

    /// Reports whether put_match can add a match of length bytes at offset. None can for a sink
    /// that takes copies, which the emitters report (Go's `copies`). Without O, the caller knows
    /// that parse_opts is not set: split_below is 0 or 32, and operations are of up to MAX_LONG
    /// bytes.
    #[inline(always)]
    pub(super) fn one_op<const O: bool>(&self, offset: usize, length: usize) -> bool {
        let no_split = offset >= length || offset >= self.split_below;
        !(Sk::ON && Sk::copies())
            && if O {
                no_split && (length <= MAX_LEN || self.one_len(length) && offset >= MAX_LEN)
            } else {
                length <= MAX_LEN && no_split || length <= MAX_LONG && offset >= MAX_LEN
            }
    }

    /// Reports whether a literal run or match of n bytes fits one operation: at most max_op
    /// bytes, and no split.
    #[inline(always)]
    fn one_len(&self, n: usize) -> bool {
        // Most are short, and fit without loading the limits: max_op is at least 64.
        n <= MAX_LEN || n <= self.max_op && n - (MAX_LEN + 1) >= self.split_len
    }

    /// Adds the symbol of a match offset, and returns its raw bits and their count for put_bits.
    #[inline(always)]
    pub(super) fn put_offset(&mut self, offset: usize) -> (u64, usize) {
        // With the 8, offsets below 16 code as themselves without raw bits, and need no branch.
        let b = (usize::BITS - (offset | 8).leading_zeros()) as usize - 4;
        self.s.offc[self.n_offc & (CHUNK_OPS - 1)] = (8 * b + (offset >> b)) as u8;
        self.n_offc += 1;
        ((offset & ((1 << b) - 1)) as u64, b)
    }

    /// Adds the n raw bits of v.
    #[inline(always)]
    pub(super) fn put_bits(&mut self, (v, n): (u64, usize)) {
        // Store and advance without a branch, since the stores come at an irregular pace.
        // raw has room, as the offsets of a chunk have at most 20 raw bits each.
        let acc = self.acc | v << (self.nacc & 63);
        let n = n + self.nacc;
        let i = self.n_raw & (RAW_SIZE - 1);
        self.s.raw[i..i + 4].copy_from_slice(&(acc as u32).to_le_bytes());
        let k = n >> 5;
        self.n_raw += k << 2;
        (self.acc, self.nacc) = (acc >> ((k << 5) & 63), n & 31);
    }

    /// Adds the literal length ll, at most MAX_LONG, and returns the literal bit of the operation.
    #[inline(always)]
    pub(super) fn put_ll(&mut self, ll: usize) -> u8 {
        // Operations with and without literals alternate unpredictably, so don't branch on it.
        let n = ll.min(1);
        self.s.ll[self.n_ll & (CHUNK_OPS - 1)] = ll.min(MAX_LEN + 1) as u8;
        self.n_ll += n;
        if ll > MAX_LEN {
            self.s.esc[self.n_esc & (2 * CHUNK_OPS - 1)] = (ll - MAX_LEN - 1) as u8;
            self.n_esc += 1;
        }
        (n as u8) << 1
    }

    /// Adds the ll plain literals at src[from..], where ll is at most MAX_LONG. src has at least
    /// MAX_LEN bytes from from, so the literals, as long as src, have as much room after them.
    #[inline(always)]
    pub(super) fn put_lits(&mut self, src: &[u8], from: usize, ll: usize) {
        let n = self.n_lits;
        if ll > MAX_LEN {
            self.s.buf[n..n + ll].copy_from_slice(&src[from..from + ll]);
        } else {
            // An array copy inlines, where LLVM merges two copy_from_slice into one memcpy call.
            let d: &mut [u8; MAX_LEN] = (&mut self.s.buf[n..n + MAX_LEN]).try_into().unwrap();
            *d = src[from..from + MAX_LEN].try_into().unwrap();
        }
        self.n_lits += ll;
        self.pos += ll;
    }

    /// Adds an operation with the literal and repeat bits t, and a match at offset that satisfies
    /// one_op. The offset becomes the repeat offset. It returns whether the chunk is full.
    #[inline(always)]
    pub(super) fn put_match(&mut self, mut t: u8, offset: usize, length: usize) -> bool {
        self.rep = offset;
        if length > MAX_LEN {
            self.s.esc[self.n_esc & (2 * CHUNK_OPS - 1)] = (length - MAX_LEN - 1) as u8;
            self.n_esc += 1;
            t |= ((MAX_LEN + 1) << 2) as u8;
        } else {
            t |= (length as u8) << 2;
            self.overlap = self.overlap || offset < length;
        }
        self.s.tok[self.n_tok & (CHUNK_OPS - 1)] = t;
        self.n_tok += 1;
        self.pos += length;
        self.n_tok == CHUNK_OPS
    }

    /// Adds an operation with the literal bit t that copies entry idx of the phrase book, of
    /// length bytes (`SPEC_DICT.md` 2.4): its number in raw bits, and no offset. The repeat offset
    /// stays. It returns whether the chunk is full. An entry of no bytes would break the chunk's
    /// rule of a byte of output for each operation.
    #[inline(always)]
    pub(super) fn put_entry(&mut self, t: u8, idx: usize, length: usize) -> bool {
        debug_assert!(length > 0, "an entry of no bytes");
        let b = (usize::BITS - 1 - (idx + 1).leading_zeros()) as usize;
        self.put_bits(((idx + 1 - (1 << b)) as u64, b));
        self.s.tok[self.n_tok & (CHUNK_OPS - 1)] = t | ((ENT_CODE + b) << 2) as u8;
        self.n_tok += 1;
        self.ents += 1;
        if Sk::ON {
            Sk::entry(idx);
        }
        self.pos += length;
        self.n_tok == CHUNK_OPS
    }

    /// Adds lits, then an operation that copies entry idx of the phrase book, of length bytes.
    pub(super) fn emit_entry_lits(&mut self, mut lits: &[u8], idx: usize, length: usize) {
        if !self.one_len(lits.len()) {
            lits = self.long_lits(lits);
        }
        let mut t = 0;
        if !lits.is_empty() {
            t = self.put_ll(lits.len());
            self.add_lits(lits, self.rep);
            self.pos += lits.len();
        }
        if self.put_entry(t, idx, length) {
            self.end_chunk();
        }
    }

    /// Adds plain literals, or with delta literals, both kinds for an operation with repeat
    /// offset rep.
    fn add_lits(&mut self, lits: &[u8], rep: usize) {
        if self.delta_div != 0 {
            self.delta_lits(lits, rep);
        } else {
            let n = self.n_lits;
            self.s.buf[n..n + lits.len()].copy_from_slice(lits);
            self.n_lits += lits.len();
        }
    }

    /// Adds lits, then a match of length bytes at offset.
    pub(super) fn emit_copy_lits(&mut self, mut lits: &[u8], offset: usize, length: usize) {
        if !self.one_len(lits.len()) {
            lits = self.long_lits(lits);
        }
        if Sk::ON {
            self.copied(self.pos + lits.len(), offset, length, false);
        }
        let prev = self.rep;
        self.rep = offset;
        let b = self.put_offset(offset);
        self.put_bits(b);
        if lits.len() > MAX_LEN || length > MAX_LEN || offset < length && offset < self.split_below
        {
            self.emit_long(lits, prev, 0, length);
            return;
        }
        let mut t = 0;
        if !lits.is_empty() {
            t = 2;
            self.s.ll[self.n_ll] = lits.len() as u8;
            self.n_ll += 1;
            self.add_lits(lits, prev);
            self.pos += lits.len();
        }
        self.overlap = self.overlap || offset < length;
        self.s.tok[self.n_tok] = t | (length as u8) << 2;
        self.n_tok += 1;
        self.pos += length;
        if self.n_tok == CHUNK_OPS {
            self.end_chunk();
        }
    }

    /// Adds lits, then a match of length bytes at the repeat offset.
    pub(super) fn emit_repeat_lits(&mut self, mut lits: &[u8], length: usize) {
        if !self.one_len(lits.len()) {
            lits = self.long_lits(lits);
        }
        if Sk::ON {
            self.copied(self.pos + lits.len(), self.rep, length, true);
        }
        if lits.len() > MAX_LEN
            || length > MAX_LEN
            || self.rep < length && self.rep < self.split_below
        {
            self.emit_long(lits, self.rep, 1, length);
            return;
        }
        let mut t = 1;
        if !lits.is_empty() {
            t |= 2;
            self.s.ll[self.n_ll] = lits.len() as u8;
            self.n_ll += 1;
            self.add_lits(lits, self.rep);
            self.pos += lits.len();
        }
        self.overlap = self.overlap || self.rep < length;
        self.s.tok[self.n_tok] = t | (length as u8) << 2;
        self.n_tok += 1;
        self.pos += length;
        if self.n_tok == CHUNK_OPS {
            self.end_chunk();
        }
    }

    /// Adds a match of length bytes at offset, without literals.
    pub(super) fn emit_copy(&mut self, offset: usize, length: usize) {
        debug_assert!(self.pos > 0, "first operation without literals");
        if Sk::ON {
            self.copied(self.pos, offset, length, false);
        }
        self.rep = offset;
        let b = self.put_offset(offset);
        self.put_bits(b);
        self.emit_long(&[], 0, 0, length);
    }

    /// Gives Sk the match of length bytes at offset that starts at pos of the content and the
    /// block, as a copy, or a repeat with repeat. Go's `copied`.
    fn copied(&self, pos: usize, offset: usize, length: usize, repeat: bool) {
        let pos = pos - self.dict.map_or(0, Dict::content_size);
        Sk::copy(pos, length, offset, repeat);
    }

    /// Adds the literals src[lit..base] and a match of n bytes at offset off, or the repeat
    /// offset if rep, which self.align may move. The parsers call it out of line, so the moves
    /// cost nothing without near_align. Go's `emitNear`.
    #[inline(never)]
    pub(super) fn emit_near(
        &mut self,
        src: &[u8],
        lit: usize,
        base: usize,
        off: usize,
        n: usize,
        rep: bool,
    ) {
        let (off, rep) = self.align.choose(src, lit, base, off, n, rep);
        if rep {
            self.emit_repeat_lits(&src[lit..base], n);
        } else {
            self.emit_copy_lits(&src[lit..base], off, n);
        }
        self.align.add(base, n, off);
    }

    /// Adds operations of only literals from lits, until the rest fits the operation of the match
    /// after them, and returns the rest.
    // Not inlined: the emitters that call it then save fewer registers.
    #[inline(never)]
    fn long_lits<'l>(&mut self, mut lits: &'l [u8]) -> &'l [u8] {
        while !self.one_len(lits.len()) {
            let mut n = self.max_op;
            if lits.len().wrapping_sub(MAX_LEN + 1) < self.split_len {
                n = MAX_LEN;
            }
            self.emit_long(&lits[..n], self.rep, 1, 0);
            lits = &lits[n..];
        }
        lits
    }

    /// Adds an operation with lits, which fit one operation (one_len), and a match of length
    /// bytes at self.rep, split into more operations if needed. t is the repeat bit of the
    /// operation, and prev the repeat offset before it. The offset of the match must already be
    /// added.
    fn emit_long(&mut self, lits: &[u8], prev: usize, mut t: u8, mut length: usize) {
        if !lits.is_empty() {
            let mut n = lits.len();
            t |= 2;
            if n > MAX_LEN {
                self.s.esc[self.n_esc] = (n - MAX_LEN - 1) as u8;
                self.n_esc += 1;
                n = MAX_LEN + 1;
            }
            self.s.ll[self.n_ll] = n as u8;
            self.n_ll += 1;
            self.add_lits(lits, prev);
            self.pos += lits.len();
        }
        let (mut step, mut split, offset) = (MAX_LEN, false, self.rep);
        if length == 0 || self.rep >= self.split_below {
            if self.rep >= MAX_LEN {
                step = MAX_LONG;
            }
        } else if self.budget && self.split_cost > split_budget(self.chunk_ops()) {
            (self.no_overlap, self.split_below) = (false, 0);
        } else {
            (step, split) = (self.rep, true);
        }
        let mut cost = -(length.div_ceil(MAX_LEN) as isize);
        loop {
            let mut n = length.min(step);
            if !self.one_len(n) {
                n = n.min(self.max_op);
                if n - (MAX_LEN + 1) < self.split_len {
                    n = MAX_LEN;
                }
            }
            if n > MAX_LEN {
                self.s.esc[self.n_esc] = (n - MAX_LEN - 1) as u8;
                self.n_esc += 1;
                t |= ((MAX_LEN + 1) << 2) as u8;
            } else {
                t |= (n as u8) << 2;
                self.overlap = self.overlap || self.rep < n;
            }
            self.s.tok[self.n_tok] = t;
            self.n_tok += 1;
            self.pos += n;
            length -= n;
            cost += 1;
            if self.n_tok == CHUNK_OPS {
                self.end_chunk();
            }
            if length == 0 {
                if split {
                    // The parsers continue from the offset of the match as the repeat offset, as
                    // without the split: they find most matches of short runs by it. An operation
                    // of no bytes sets it, while the chunk outputs more bytes than it has
                    // operations. Else the parsers take the multiple.
                    if self.rep != offset && self.pos - self.chunk_pos > self.chunk_ops() {
                        let b = self.put_offset(offset);
                        self.put_bits(b);
                        self.rep = offset;
                        self.s.tok[self.n_tok] = 0;
                        self.n_tok += 1;
                        cost += 2;
                        if self.n_tok == CHUNK_OPS {
                            self.end_chunk();
                        }
                    }
                    self.split_cost += cost;
                }
                return;
            }
            t = 1;
            if split
                && step < length
                && n == step
                && (step < self.split_below || step < MAX_LEN && length > 2 * MAX_LEN)
            {
                // The output repeats every rep bytes, and now holds at least twice that, so twice
                // the offset matches too. A piece that split_long cut shorter than the offset
                // doesn't; the next piece then can't overlap. Below 32, a long rest goes on
                // doubling past split_below, to operations of up to 288 bytes.
                self.rep *= 2;
                let b = self.put_offset(self.rep);
                self.put_bits(b);
                (t, step) = (0, self.rep);
                cost += 1;
                if step >= self.split_below {
                    if step >= MAX_LEN {
                        step = MAX_LONG;
                    } else if length <= 2 * MAX_LEN {
                        // The rest goes as without splits.
                        step = MAX_LEN;
                    }
                }
            } else if step == MAX_LEN
                && (self.knobs.long_runs && length > 2 * MAX_LEN
                    || self.no_overlap && self.n_tok as isize == self.tok0 && self.rep < MAX_LEN)
            {
                // The output now holds 32 bytes of the period, so the first multiple of it from 32
                // matches too, in operations of up to 288 bytes. A chunk that the budget stopped
                // splitting ended in the match, and the next continues it so, as it splits.
                self.rep *= MAX_LEN.div_ceil(self.rep);
                let b = self.put_offset(self.rep);
                self.put_bits(b);
                (t, step, split) = (0, MAX_LONG, self.no_overlap);
            }
        }
    }

    /// Adds lits, and their delta literals (SPEC_SIMD.md 4.5), for an operation at self.pos with
    /// repeat offset rep.
    fn delta_lits(&mut self, lits: &[u8], rep: usize) {
        let n = self.n_lits;
        let s = &mut *self.s;
        s.buf[n..n + lits.len()].copy_from_slice(lits);
        self.n_lits += lits.len();
        self.op_lits = self.n_lits;
        let dl = &mut s.buf[self.dlits + n..self.dlits + self.n_lits];
        if self.delta_div > 0 {
            dl.copy_from_slice(lits);
        }
        // The no-overlap flag raises the references to 32 (SPEC_SIMD.md 4.5), so a chunk that
        // doesn't can't have it.
        let mut r = rep.min(self.pos);
        let raised = rep.max(MAX_LEN).min(self.pos);
        if self.no_overlap {
            r = raised;
        } else if r != raised {
            self.delta_short = true;
        }
        if r == 0 {
            return;
        }
        let (dl, rf) = (
            &mut dl[..lits.len().min(MAX_LEN)],
            &self.src[self.pos - r..],
        );
        if r >= MAX_LEN {
            for (d, &b) in dl.iter_mut().zip(rf) {
                *d = d.wrapping_sub(b);
            }
            return;
        }
        for (j, d) in dl.iter_mut().enumerate() {
            *d = d.wrapping_sub(rf[j % r]);
        }
    }

    /// Codes the streams of the current chunk to out and its record to chunk_recs. With
    /// big_chunks, the first fill of the streams moves to the spill instead, and the second starts
    /// at 1, so the chunk has 2*CHUNK_OPS-1 operations. The raw bits go on in acc.
    pub(super) fn end_chunk(&mut self) {
        if self.opts.big_chunks && self.tok0 == 0 && self.n_tok == CHUNK_OPS {
            let s = &mut *self.s;
            let sp = s.spill.get_or_insert_with(Spill::new);
            sp.tok[..CHUNK_OPS].copy_from_slice(&s.tok[..]);
            sp.ll[..self.n_ll].copy_from_slice(&s.ll[..self.n_ll]);
            sp.offc[..self.n_offc].copy_from_slice(&s.offc[..self.n_offc]);
            sp.esc[..self.n_esc].copy_from_slice(&s.esc[..self.n_esc]);
            sp.raw[..self.n_raw].copy_from_slice(&s.raw[..self.n_raw]);
            (sp.n_ll, sp.n_offc, sp.n_esc, sp.n_raw) =
                (self.n_ll, self.n_offc, self.n_esc, self.n_raw);
            (self.n_tok, self.tok0) = (1, 1 - CHUNK_OPS as isize);
            (self.n_ll, self.n_offc, self.n_esc, self.n_raw) = (0, 0, 0, 0);
            return;
        }
        while self.nacc > 0 {
            self.s.raw[self.n_raw] = self.acc as u8;
            self.n_raw += 1;
            self.acc >>= 8;
            self.nacc = self.nacc.saturating_sub(8);
        }
        (self.acc, self.nacc) = (0, 0);
        // The parsers' operations average at least 4 bytes, so 8 MiB fits in MAX_CHUNKS chunks.
        // Fail the block if not.
        self.chunks += 1;
        if self.chunks > MAX_CHUNKS {
            self.out.limit = -1;
        }
        // A block that is already too large fails, so don't code more.
        if self.out.fits(self.s.chunk_recs.len()) {
            if self.ents > 0 && !self.s.tok_tabs.is_empty() {
                expand_tok_tabs(&mut self.s.chunk_recs, &mut self.s.tok_tabs);
            }
            let tb = self.table_bits();
            let mut flags = 0;
            if !self.overlap && (self.delta_div >= 0 || !self.delta_short) {
                flags = 2;
            }
            if self.delta_div < 0 {
                flags |= 1;
            }
            let s = &mut *self.s;
            let (rec, size) = (s.chunk_recs.len(), self.out.n + s.chunk_recs.len());
            let (out, recs) = (&mut self.out, &mut s.chunk_recs);
            let (n_tok, n_ll, n_offc, n_esc, n_raw) =
                (self.n_tok, self.n_ll, self.n_offc, self.n_esc, self.n_raw);
            let (tok, ll, offc, esc, raw) = match s.spill.as_deref_mut() {
                // The second fill of a big chunk goes after the first, without its token at 0.
                Some(sp) if self.tok0 < 0 => (
                    join(&mut sp.tok[..], CHUNK_OPS, &s.tok[1..n_tok]),
                    join(&mut sp.ll[..], sp.n_ll, &s.ll[..n_ll]),
                    join(&mut sp.offc[..], sp.n_offc, &s.offc[..n_offc]),
                    join(&mut sp.esc[..], sp.n_esc, &s.esc[..n_esc]),
                    join(&mut sp.raw[..], sp.n_raw, &s.raw[..n_raw]),
                ),
                _ => (
                    &s.tok[self.tok_start..n_tok],
                    &s.ll[..n_ll],
                    &s.offc[..n_offc],
                    &s.esc[..n_esc],
                    &s.raw[..n_raw],
                ),
            };
            let pc = PutCfg {
                fast_code: self.fast_code,
                lit_save: 0,
                table_bits: tb,
                ent: self.ent,
                shape: self.opts.shape,
                tabs: self.dict.and_then(Dict::tables),
                tok4: self.ents > 0,
            };
            recs.push(flags);
            let new = s.c.put::<Sk>(out, recs, TOK, tok, pc);
            // A token table of a block that may yet take entries.
            if let Some((at, mode)) = new
                && self.ents == 0
                && (self.chains.is_some() || self.keys)
            {
                s.tok_tabs.push(at << 1 | (mode - CODE_LENS));
            }
            s.c.put::<Sk>(out, recs, LL, ll, pc);
            s.c.put::<Sk>(out, recs, OFFC, offc, pc);
            s.c.put::<Sk>(out, recs, ESC, esc, pc);
            if out.room() < raw.len() {
                out.limit = -1;
            } else {
                out.append(raw);
                put_uvarint(recs, (raw.len() as u64) << 3);
            }
            if self.delta_div > 0 && self.delta_chunk(self.out.n + self.s.chunk_recs.len() - size) {
                self.s.chunk_recs[rec] |= 1;
                if self.delta_short {
                    self.s.chunk_recs[rec] &= !2;
                }
            }
        }
        (self.n_tok, self.tok0) = (self.tok_start, self.tok_start as isize);
        (self.n_ll, self.n_offc, self.n_esc, self.n_raw) = (0, 0, 0, 0);
        (self.overlap, self.delta_short) = (false, false);
        (self.split_cost, self.chunk_pos) = (0, self.pos);
        if self.budget {
            (self.no_overlap, self.split_below) = (true, MAX_LEN);
        }
    }

    /// The operations of the current chunk.
    pub(super) fn chunk_ops(&self) -> usize {
        (self.n_tok as isize - self.tok0) as usize
    }

    /// finish codes the literals and completes the block. It returns its size, or 0 if it is too
    /// large.
    pub(crate) fn finish(&mut self) -> usize {
        if !self.out.fits(self.s.chunk_recs.len()) {
            return 0;
        }
        // On incompressible data, coding the literals takes most of the time, only to fail the
        // block.
        let room = self.out.limit - (self.out.n + self.s.chunk_recs.len()) as isize;
        if self.delta_div <= 0 && !self.lits_fit(room) {
            return 0;
        }
        let tb = self.table_bits();
        let (s, tail) = (&mut *self.s, self.tail);
        s.buf[self.n_lits..self.n_lits + tail.len()].copy_from_slice(tail);
        self.n_lits += tail.len();
        if self.ents > 0 {
            // The header of 4 bytes that reset wrote. A block without entries stays of type 2,
            // with the tables of one.
            let n = self.src.len() - self.dict.map_or(0, Dict::content_size);
            put_uvarint_at(self.out.b, (SIMD_PHRASE_BLOCK_TYPE as u64) << 24 | n as u64);
        }
        if !s.chunk_recs.is_empty() {
            self.out.append(&s.chunk_recs);
            self.out.append_rvarint(s.chunk_recs.len() as u64);
        }
        // The LZ section starts after the 4 byte size and the flags.
        let lz = self.out.n - 5;
        s.lit_recs.clear();
        // Plain and delta literals go in separate literal blocks. The literals after the
        // operations are plain.
        if s.switches.len() & 1 == 1 {
            s.switches.push(self.op_lits);
        }
        s.switches.push(self.n_lits);
        let lits = [&s.buf[..], &s.buf[self.dlits..]];
        let cuts = s.split.lit_blocks(self.split_lits, lits, &s.switches, tb);
        let pc = PutCfg {
            fast_code: self.fast_code,
            lit_save: self.lit_save,
            table_bits: tb,
            ent: self.ent,
            shape: self.opts.shape,
            tabs: self.dict.and_then(Dict::tables),
            tok4: false,
        };
        let mut i = 0;
        for c in cuts.windows(2) {
            // Blocks don't span runs.
            while s.switches[i] <= c[0] {
                i += 1;
            }
            let (k, at) = if i & 1 == 1 || self.delta_div < 0 {
                (DELTA, self.dlits)
            } else {
                (LITS, 0)
            };
            let v = &s.buf[at + c[0]..at + c[1]];
            s.c.put::<Sk>(&mut self.out, &mut s.lit_recs, k, v, pc);
            if !self.out.fits(s.lit_recs.len()) {
                return 0;
            }
        }
        self.out.append(&s.lit_recs);
        self.out.append_rvarint(s.lit_recs.len() as u64);
        self.out.append_rvarint(lz as u64);
        if self.out.n as isize > self.out.limit {
            return 0;
        }
        self.out.n
    }

    /// Returns the estimated size of lits in bits, for the parsers.
    pub(super) fn lit_bits(&mut self, lits: &[u8]) -> usize {
        self.s.c.lit_bits(lits)
    }

    /// Returns what a new table costs on top of its size. LevelUltraSIMD costs it nothing, unless
    /// entropy_limit asks to trade size for decode time.
    pub(super) fn table_bits(&self) -> usize {
        if self.free_tables && self.opts.entropy == 0 {
            0
        } else {
            8 * self.ent.tab
        }
    }

    /// Reports whether the literals, with the tail, can fit in room bytes.
    fn lits_fit(&mut self, room: isize) -> bool {
        let need = (self.n_lits + self.tail.len()) as isize - room;
        if need <= 0 {
            return true;
        }
        let s = &mut *self.s;
        let need = s.c.sample_save(&s.buf[..self.n_lits], need);
        s.c.sample_save(self.tail, need) <= 0
    }

    /// Reports whether the current chunk, with lz bytes of operations, takes delta literals: when
    /// they are estimated to save 1/delta_div of the chunk. It records where the literals switch.
    fn delta_chunk(&mut self, lz: usize) -> bool {
        let start = self.chunk_lits;
        self.chunk_lits = self.op_lits;
        if start == self.op_lits {
            return false;
        }
        let s = &mut *self.s;
        let raw = s.c.lit_bits(&s.buf[start..self.op_lits]) as isize;
        let delta =
            s.c.lit_bits(&s.buf[self.dlits + start..self.dlits + self.op_lits]) as isize;
        let d = raw - delta > (raw + 8 * lz as isize) / self.delta_div;
        if d != (s.switches.len() & 1 == 1) {
            s.switches.push(start);
        }
        d
    }
}

impl LitSplit {
    /// Returns the boundaries of the literal blocks of the runs that end at ends, from 0. Run i
    /// holds `lits[i & 1]` from the end of run i-1. With split_lits, the blocks are on LIT_SEG
    /// boundaries of each run, chosen for the smallest estimated size. Otherwise, or if that
    /// takes more than MAX_LIT_BLOCKS blocks, the blocks of each run are equal. A new table costs
    /// table_bits on top of its size.
    fn lit_blocks(
        &mut self,
        split_lits: bool,
        lits: [&[u8]; 2],
        ends: &[usize],
        table_bits: usize,
    ) -> &[usize] {
        self.cuts.clear();
        self.cuts.push(0);
        if split_lits {
            let mut start = 0;
            for (i, &end) in ends.iter().enumerate() {
                self.split(&lits[i & 1][start..end], start, table_bits);
                start = end;
            }
            // A run of n literals takes up to ceil(n/LIT_SEG) blocks, so runs that end in
            // partial segments can take a few more than MAX_LIT_BLOCKS. Equal blocks take fewer
            // than 8 MiB/65535 plus one per run, at most 257: chunks switch between plain and
            // delta literals at most once each, which leaves at most MAX_CHUNKS+1 runs with
            // literals.
            if self.cuts.len() <= MAX_LIT_BLOCKS + 1 {
                return &self.cuts;
            }
            self.cuts.truncate(1);
        }
        let mut start = 0;
        for &end in ends {
            if end > start {
                let parts = (end - start).div_ceil(pivco::MAX_BLOCK_SIZE);
                let size = (end - start).div_ceil(parts);
                self.cuts.extend((start + size..end).step_by(size));
                self.cuts.push(end);
            }
            start = end;
        }
        &self.cuts
    }

    /// Adds the ends of the literal blocks of lits, which start at start, on LIT_SEG boundaries
    /// chosen for the smallest estimated size.
    fn split(&mut self, lits: &[u8], start: usize, table_bits: usize) {
        let n = lits.len().div_ceil(LIT_SEG);
        self.segs.clear();
        self.segs.resize(n, [0; 256]);
        for (seg, l) in self.segs.iter_mut().zip(lits.chunks(LIT_SEG)) {
            for &b in l {
                seg[b as usize] += 1;
            }
        }
        // cost[i] is the smallest size of the first i segments, and from[i] where its last block
        // starts.
        self.dp.clear();
        self.dp.resize(2 * n + 2, 0);
        let (cost, from) = self.dp.split_at_mut(n + 1);
        cost[0] = 0;
        for i in 1..=n {
            cost[i] = usize::MAX;
            let mut h = [0u64; 256];
            for j in (i.saturating_sub(pivco::MAX_BLOCK_SIZE / LIT_SEG)..i).rev() {
                for (v, &f) in h.iter_mut().zip(&self.segs[j]) {
                    *v += f as u64;
                }
                // An entry is about 3 bytes.
                let n = (i * LIT_SEG).min(lits.len()) - j * LIT_SEG;
                let c = cost[j] + 3 * 8 + lit_bits(&h, n, table_bits);
                if c < cost[i] {
                    (cost[i], from[i]) = (c, j);
                }
            }
        }
        let k = self.cuts.len();
        let mut i = n;
        while i > 0 {
            self.cuts.push(start + (i * LIT_SEG).min(lits.len()));
            i = from[i];
        }
        self.cuts[k..].reverse();
    }
}

/// Estimates the size in bits of a literal block of n values with histogram h: stored, or its
/// entropy plus the overhead of a block with a new table of about 16 bytes, which costs
/// table_bits more. The entropy is cheaper than building the tables, which would dominate the
/// encoding of literal-heavy data. Go's `simdLitBits`.
fn lit_bits(h: &[u64; 256], n: usize, table_bits: usize) -> usize {
    if n < MIN_CODED {
        return 8 * n;
    }
    // n*log2(n) - sum(f*log2(f)), in 1/256 bits.
    let mut e = (n * log2(n as u64)) as isize;
    for &f in h {
        if f > 1 {
            e -= (f as usize * log2(f)) as isize;
        }
    }
    (8 * n).min((e >> 8).max(0) as usize + BLOCK_BITS + table_bits + 16 * 8)
}

/// Returns a lower bound of the entropy in bits of the counts h of n values (Go's
/// `simdEntropyBits`). log2 is within -1.88 and +0.5 of 256*log2, so n*log2(n) - sum(f*log2(f)) in
/// 1/256 bits, as lit_bits computes it, is at most 2.38n above 256 times the entropy.
fn entropy_bits(h: &[u64], n: usize) -> usize {
    let mut e = (n * log2(n as u64)) as isize - (5 * n).div_ceil(2) as isize;
    for &f in h {
        if f > 1 {
            e -= (f as usize * log2(f)) as isize;
        }
    }
    (e.max(0) >> 8) as usize
}

/// Returns log2(x) for x > 0 in 1/256 units, from the 9 top bits of x (Go's `simdLog2`).
pub(super) fn log2(x: u64) -> usize {
    let b = 63 - x.leading_zeros() as usize;
    (b << 8) + LOG2_FRAC[((x << (63 - b)) >> 55 & 0xff) as usize] as usize
}

impl Coder {
    /// histogram sets hist[..syms] to the counts of v, whose values are below syms.
    pub(super) fn histogram(&mut self, v: &[u8], syms: usize) {
        self.hist[..syms].fill(0);
        self.pv.histogram(&mut self.hist, v);
    }

    /// Returns the estimated size of lits in bits.
    fn lit_bits(&mut self, lits: &[u8]) -> usize {
        self.histogram(lits, 256);
        self.tmp[0].set_code(&self.hist, 256);
        self.tmp[0].cost(&self.hist, 256).0
    }

    /// Returns need less the bytes that coding lits in blocks of up to pivco::MAX_BLOCK_SIZE saves,
    /// estimated from the entropy of 16 samples of 256 bytes spread over each block. It stops when
    /// need is met, as no block codes larger than stored. The samples' entropy is lower than the
    /// block's on average, so literals that coding would fit rarely fail.
    fn sample_save(&mut self, mut lits: &[u8], mut need: isize) -> isize {
        const RUNS: usize = 16;
        const RUN: usize = 4096 / RUNS;
        while !lits.is_empty() && need > 0 {
            let v = &lits[..lits.len().min(pivco::MAX_BLOCK_SIZE)];
            lits = &lits[v.len()..];
            let mut s = v;
            if v.len() > self.sample.len() {
                // One histogram of all samples is faster than one per sample.
                for i in 0..RUNS {
                    let at = i * (v.len() - RUN) / (RUNS - 1);
                    self.sample[i * RUN..(i + 1) * RUN].copy_from_slice(&v[at..at + RUN]);
                }
                s = &self.sample[..];
            }
            *self.hist = [0; 256];
            self.pv.histogram(&mut self.hist, s);
            let bits = entropy_bits(&*self.hist, s.len()) * v.len() / s.len();
            need -= v.len() as isize - (bits / 8) as isize;
        }
        need
    }

    /// Reshapes the new code lengths tmp[0] of stream k, whose values are below syms, to decode
    /// faster (shape_tables). Its unused values that may get codes are those valid in the stream.
    /// Go's `shape`.
    fn shape(&mut self, k: usize, syms: usize) {
        let (lo, hi) = match k {
            TOK => (0, 2 * CODE_BYTES[TOK]),
            LL | OFFC => (1, syms),
            _ => (0, syms),
        };
        // The counts above syms are those of earlier streams.
        let mut h = *self.hist;
        h[syms..].fill(0);
        let t = &mut self.tmp[0];
        if self
            .shaper
            .get_or_insert_default()
            .shape(&h, &mut t.lens, lo, hi)
        {
            t.n = pack_nibbles(&mut t.b, &t.lens[..syms]);
        }
    }

    /// put appends the values v of stream k to out, and their entry to recs. k is DELTA for delta
    /// literals. It takes the smallest of storing v, the current table, the dictionary tables and
    /// new tables for v, which cost table_bits on top of their size.
    /// With lit_save, literals are stored unless coding them saves more than that part of their
    /// size (see Encoder::lit_save).
    /// With fast_code, it takes the current or a dictionary table when that is smaller than
    /// storing, and otherwise only tries one new table.
    /// If v doesn't fit, the block fails.
    /// It returns the offset in recs and the mode of the new table it wrote, if it wrote one.
    fn put<Sk: Sink>(
        &mut self,
        out: &mut Out,
        recs: &mut Vec<u8>,
        k: usize,
        v: &[u8],
        pc: PutCfg,
    ) -> Option<(usize, usize)> {
        let PutCfg {
            fast_code,
            lit_save,
            table_bits,
            ent,
            shape,
            tabs,
            tok4,
        } = pc;
        let layout = k;
        let k = k.min(LITS);
        // The values of the stream are below syms. New tables take code_bytes or class_bytes.
        let (mut syms, mut code_bytes) = (2 * CODE_BYTES[k], CODE_BYTES[k]);
        let (mut class_bytes, mut max_entropy) = (CLASS_BYTES[layout], MAX_ENTROPY[k]);
        if k == TOK && tok4 {
            // The tokens of a block with entries (SPEC_DICT.md 2.4).
            (syms, code_bytes) = (ENT_TOKS, ENT_TOKS / 2);
            (class_bytes, max_entropy) = (ENT_CLASS_BYTES, ENT_MAX_ENTROPY);
        }
        // Coding v must take fewer bytes than limit, which the entropy limit can make negative.
        let mut limit = v.len() as isize;
        if k == LITS && lit_save > 0 {
            limit -= (v.len() >> lit_save) as isize;
        }
        let ent_limit =
            (v.len() as isize - ent.save as isize).min(((v.len() * ent.bits) >> 6) as isize);
        limit = limit.min(ent_limit);
        let (mut best, mut best_bits) = (None, 8 * limit.max(0) as usize);
        let block_bits = if fast_code != 0 {
            FAST_BLOCK_BITS
        } else {
            BLOCK_BITS
        };
        // The tables of the dictionary for v: delta literals take those of the literals.
        let dict_tabs = tabs.map_or(&[][..], |t| t.stream(k));
        // As MIN_CODED, for block_bits. The escapes of a chunk can be more than a pivco block holds.
        let coded = limit > 0 && v.len() > block_bits / 7 && v.len() <= pivco::MAX_BLOCK_SIZE;
        if coded {
            self.histogram(v, syms);
            if self.have[k]
                && take(
                    &self.cur[k].lens,
                    &self.hist,
                    syms,
                    block_bits,
                    &mut best_bits,
                )
            {
                best = Some(Pick::Cur);
            }
            // Dictionary tables cost no table bytes, as decoders build them once (SPEC_DICT.md
            // 2.3).
            for (i, t) in dict_tabs.iter().enumerate() {
                if take(t.lens(), &self.hist, syms, block_bits, &mut best_bits) {
                    best = Some(Pick::Dict(i));
                }
            }
            if fast_code == 0 || best.is_none() {
                // No prefix code codes v in fewer bits than its entropy, so new tables that can't
                // win with that aren't built. The entropy is at most MAX_ENTROPY per value, so it
                // is only computed when it can stop a table.
                let mut low = table_bits + block_bits;
                if low < best_bits
                    && best_bits <= low + ((v.len() * max_entropy + 255) >> 8) + 8 * code_bytes
                {
                    low += entropy_bits(&self.hist[..syms], v.len());
                }
                if v.len() >= fast_code && low + 8 * code_bytes < best_bits {
                    let t = &mut self.tmp[0];
                    t.set_code(&self.hist, syms);
                    let extra = table_bits + 8 * t.n + block_bits;
                    if take(&t.lens, &self.hist, syms, extra, &mut best_bits) {
                        best = Some(Pick::Tmp(0));
                    }
                }
                if (fast_code == 0 || v.len() < fast_code) && low + 8 * class_bytes < best_bits {
                    let t = &mut self.tmp[1];
                    t.set_class(layout, &self.hist, syms);
                    let extra = table_bits + 8 * t.n + block_bits;
                    if take(&t.lens, &self.hist, syms, extra, &mut best_bits) {
                        best = Some(Pick::Tmp(1));
                    }
                }
            }
        }
        let room = out.room();
        if let Some(pick) = best {
            if shape && matches!(pick, Pick::Tmp(0)) {
                self.shape(k, syms);
            }
            // Dictionary tables have no table bytes: they are built and shared, and never become
            // current.
            let (t, mode, n) = match pick {
                Pick::Cur => (&self.cur[k].t, CURRENT, 0),
                Pick::Dict(i) => (&dict_tabs[i], DictTables::mode(k, i), 0),
                Pick::Tmp(i) => {
                    let t = &mut self.tmp[i];
                    // Tables are only built when used.
                    t.t.set_lengths(&t.lens).expect("invalid table");
                    (&t.t, t.mode, t.n)
                }
            };
            // Only tokens and literal blocks store their number of values (SPEC_SIMD.md 2.2).
            let hdr = if k == TOK || k == LITS { 2 } else { 0 };
            if let Some(size) = t.block_size(&self.hist[..syms]).map(|b| hdr + b)
                && size <= room
                && ((size + n) as isize) < limit
            {
                let o = &mut out.b[out.n..out.n + size];
                if hdr > 0 {
                    o[..2].copy_from_slice(&(v.len() as u16).to_le_bytes());
                }
                if self.pv.encode(&mut o[hdr..], v, t).is_ok() {
                    put_uvarint(recs, (size << 3 | mode) as u64);
                    out.n += size;
                    if Sk::ON {
                        let h = &self.hist[..syms];
                        Sk::stream(layout, h, mode, size + n, fast_code, table_bits, lit_save);
                    }
                    let Pick::Tmp(i) = pick else {
                        return None;
                    };
                    let at = recs.len();
                    recs.extend_from_slice(&self.tmp[i].b[..n]);
                    self.cur[k].clone_from(&self.tmp[i]);
                    self.have[k] = true;
                    return Some((at, mode));
                }
            }
        }
        if room < v.len() {
            out.limit = -1;
            return None;
        }
        if Sk::ON && coded {
            let h = &self.hist[..syms];
            Sk::stream(layout, h, STORED, v.len(), fast_code, table_bits, lit_save);
        }
        out.append(v);
        put_uvarint(recs, (v.len() as u64) << 3);
        None
    }
}

/// What put codes a stream with, besides the values: Encoder's fast_code, lit_save, what a new
/// table costs on top of its size, the limits of entropy_limit, whether new code lengths are
/// shaped (shape_tables), the dictionary tables, if any, and whether tokens have the range of a
/// block with entries.
#[derive(Clone, Copy)]
struct PutCfg<'a> {
    fast_code: usize,
    lit_save: u32,
    table_bits: usize,
    ent: EntLimit,
    shape: bool,
    tabs: Option<&'a DictTables>,
    tok4: bool,
}

/// The table put takes: the current one, one of the dictionary, or a new one.
#[derive(Clone, Copy)]
enum Pick {
    Cur,
    Dict(usize),
    Tmp(usize),
}

/// Go's try in put: reports whether the code lengths lens code the histogram h[..syms], with
/// extra bits, in fewer bits than best_bits, which it then lowers to that.
fn take(
    lens: &[u8; 256],
    h: &[u64; 256],
    syms: usize,
    extra: usize,
    best_bits: &mut usize,
) -> bool {
    match cost(lens, h, syms) {
        (n, true) if n + extra < *best_bits => {
            *best_bits = n + extra;
            true
        }
        _ => false,
    }
}

/// Returns the size in bits of histogram h[..syms] coded with the code lengths lens, and false if
/// a value has no code.
fn cost(lens: &[u8; 256], h: &[u64; 256], syms: usize) -> (usize, bool) {
    let (mut n, mut ok) = (0u64, true);
    for (&f, &l) in h[..syms].iter().zip(lens) {
        n += f * l as u64;
        ok = ok && (f == 0 || l != 0);
    }
    (n as usize, ok)
}

impl Table {
    /// cost returns the size in bits of histogram h[..syms] coded with t, and false if a value
    /// has no code.
    pub(super) fn cost(&self, h: &[u64; 256], syms: usize) -> (usize, bool) {
        cost(&self.lens, h, syms)
    }

    /// Sets t to the Huffman code of h, as code lengths of a stream of values below syms. h must
    /// not be empty.
    pub(super) fn set_code(&mut self, h: &[u64; 256], syms: usize) {
        assert!(
            pivco::build_lengths(&h[..syms], &mut self.lens),
            "empty histogram"
        );
        self.mode = CODE_LENS;
        self.n = pack_nibbles(&mut self.b, &self.lens[..syms]);
    }

    /// Sets t to the class lengths of h for layout k (SPEC_SIMD.md 2.3). The values of the stream
    /// are below syms.
    pub(super) fn set_class(&mut self, k: usize, h: &[u64; 256], syms: usize) {
        let mut cl = [0u8; 2 * ENT_CLASS_BYTES];
        let n;
        if k == TOK {
            n = if syms > 136 {
                tok_class_lens::<ENT_TOKS>(h, &mut cl, &mut self.lens)
            } else {
                tok_class_lens::<136>(h, &mut cl, &mut self.lens)
            };
        } else {
            let lay = &LAYOUTS[k];
            let mut w = [0u64; 24];
            for (v, &c) in lay.class[..syms].iter().enumerate() {
                if c != 0xff {
                    w[c as usize] += h[v];
                }
            }
            n = lay.n;
            limited_lens(&w[..n], &lay.lim[..n], &mut cl[..n]);
            self.lens = [0; 256];
            for (v, &c) in lay.class[..syms].iter().enumerate() {
                if c != 0xff {
                    let x = cl[c as usize];
                    self.lens[v] = (x + lay.inlen[v]) & ((x + 15) >> 4).wrapping_neg();
                }
            }
        }
        self.mode = if k == DELTA { DELTA_LENS } else { CLASS_LENS };
        self.n = pack_nibbles(&mut self.b, &cl[..n]);
    }
}

fn pack_nibbles(b: &mut [u8], l: &[u8]) -> usize {
    let (pairs, rem) = l.as_chunks::<2>();
    for (dst, &[lo, hi]) in b[..pairs.len()].iter_mut().zip(pairs) {
        *dst = lo | (hi << 4);
    }
    if let [lo] = *rem {
        b[pairs.len()] = lo;
    }
    pairs.len() + rem.len()
}

/// Sets cl to the token class lengths of h (SPEC_SIMD.md A.4), and lens to the code lengths. The
/// tokens are below SYMS: 136, or ENT_TOKS in a block with entries, whose class lengths add the
/// groups of entry codes and their flag code (`SPEC_DICT.md` 2.4). It returns the number of class
/// lengths. Go's `simdTokClassLens`.
// SYMS is a constant so that the loops of the 136 tokens of blocks without entries are as fast as
// before entries: every token table of Balanced and Smallest builds class lengths.
fn tok_class_lens<const SYMS: usize>(
    h: &[u64; 256],
    cl: &mut [u8; 2 * ENT_CLASS_BYTES],
    lens: &mut [u8; 256],
) -> usize {
    const MAX: u8 = pivco::MAX_CODE_LEN as u8;
    let syms = SYMS;
    // The layout of entry codes adds 4 groups, and has those of SPEC_SIMD.md A.4 for codes 0-33.
    let grp = &TOK4_LAYOUT;
    let groups = if syms > 136 { 18 } else { 14 };
    // The flag code of match length code ml: of codes 0-31, 32-33 or entry codes.
    let fset = |ml: usize| (ml >> 5) + usize::from(ml >= ENT_CODE);
    let mut w = [0u64; 18];
    let mut fw = [[0u64; 4]; 2];
    for ml in 0..syms / 4 {
        let base = ml << 2;
        let (h0, h1, h2, h3) = (h[base], h[base + 1], h[base + 2], h[base + 3]);
        w[grp.class[ml] as usize] += h0 + h1 + h2 + h3;
        if ml < 34 {
            let fwi = &mut fw[ml >> 5];
            fwi[0] += h0;
            fwi[1] += h1;
            fwi[2] += h2;
            fwi[3] += h3;
        }
    }
    let mut f = [[0u8; 4]; 3];
    let mut max_f = [0u8; 3];
    for i in 0..2 {
        limited_lens(&fw[i], &[3; 4], &mut f[i]);
        max_f[i] = *f[i].iter().max().unwrap();
    }
    let mut n = groups + 8;
    if groups > 14 {
        // Entry codes have no flags 1 and 3, as their bit 0 must be 0, so the only complete code
        // has 1 bit for flags 0 and 2, whichever are used. limited_lens would give a code to flag
        // 1 with fewer than two of them.
        (f[2][0], f[2][2], max_f[2]) = (1, 1, 1);
        n += 4;
    }
    let mut lim = [MAX; 18];
    for ml in 0..syms / 4 {
        let c = grp.class[ml] as usize;
        lim[c] = lim[c].min(MAX - grp.inlen[ml] - max_f[fset(ml)]);
    }
    limited_lens(&w[..groups], &lim[..groups], &mut cl[..groups]);
    for (i, f) in f.iter().enumerate().take((n - groups) / 4) {
        cl[groups + 4 * i..groups + 4 * i + 4].copy_from_slice(f);
    }
    *lens = [0; 256];
    for ml in 0..syms / 4 {
        let g = cl[grp.class[ml] as usize];
        if g != 0 {
            let base_len = g + grp.inlen[ml];
            let fi = &f[fset(ml)];
            let dst = &mut lens[ml << 2..(ml << 2) + 4];
            for j in 0..4 {
                let fj = fi[j];
                dst[j] = (base_len + fj) & ((fj + 15) >> 4).wrapping_neg();
            }
        }
    }
    n
}

/// Gives the token tables at tabs in recs the form of a block with entries (`SPEC_DICT.md` 2.4):
/// code lengths of 200 tokens, the last 64 without codes, and class lengths with the groups of
/// entry codes, without codes, and their flag code. The tables keep their codes, so the chunks
/// code as they are. Only a block whose first chunks have no entries has such tables, so this is
/// rare. Go's `expandTokTabs`.
fn expand_tok_tabs(recs: &mut Vec<u8>, tabs: &mut Vec<usize>) {
    // The sizes of code and class lengths, without and with entries.
    const SIZES: [[usize; 2]; 2] = [
        [CODE_BYTES[TOK], ENT_TOKS / 2],
        [CLASS_BYTES[TOK], ENT_CLASS_BYTES],
    ];
    let grow: usize = tabs
        .iter()
        .map(|&t| SIZES[t & 1][1] - SIZES[t & 1][0])
        .sum();
    let mut r = recs.len();
    recs.resize(r + grow, 0);
    // From the last table back, the records after each table move up to w, and the table goes
    // below them.
    let mut w = recs.len();
    for &t in tabs.iter().rev() {
        let (at, s) = (t >> 1, SIZES[t & 1]);
        let end = at + s[0];
        w -= r - end;
        recs.copy_within(end..r, w);
        // Code lengths keep their bytes, and the tokens after them have none.
        let mut b = [0u8; ENT_TOKS / 2];
        b[..s[0]].copy_from_slice(&recs[at..end]);
        if t & 1 == 1 {
            // Class lengths keep groups 0-13, then have the 4 entry groups, the flag codes of
            // match length codes 0-31 and 32-33, and the flag code of entries (see
            // tok_class_lens).
            let mut l = [0u8; 2 * ENT_CLASS_BYTES];
            for i in 0..2 * s[0] {
                l[i + i / 14 * 4] = b[i / 2] >> (4 * (i & 1)) & 15;
            }
            (l[26], l[28]) = (1, 1);
            b = [0; ENT_TOKS / 2];
            for (i, &v) in l.iter().enumerate() {
                b[i / 2] |= v << (4 * (i & 1));
            }
        }
        w -= s[1];
        recs[w..w + s[1]].copy_from_slice(&b[..s[1]]);
        r = at;
    }
    tabs.clear();
}

/// Sets l to the lengths of an optimal complete prefix code for the weights w, with
/// `l[i] <= lim[i]`, using package-merge (Go's `simdLimitedLens`). Weights of 0 get no code, except
/// that a code always has at least 2 lengths. w.len() must be at most 24.
fn limited_lens(w: &[u64], lim: &[u8], l: &mut [u8]) {
    l.fill(0);
    let mut sym = [0u8; 24];
    let mut ws = [0u64; 24];
    let mut ls = [0u8; 24];
    let (mut n, mut max_lim, mut min_lim, mut sum) = (0usize, 0u8, u8::MAX, 0u64);
    for (i, &x) in w.iter().enumerate() {
        if x > 0 {
            sym[n] = i as u8;
            ws[n] = x;
            let li = lim[i];
            ls[n] = li;
            n += 1;
            max_lim = max_lim.max(li);
            min_lim = min_lim.min(li);
            sum = sum.saturating_add(x);
        }
    }
    if n < 2 {
        for (li, &wi) in l.iter_mut().zip(w) {
            if wi > 0 || n < 2 {
                if wi == 0 {
                    n += 1;
                }
                *li = 1;
            }
        }
        return;
    }
    if n == 2 && min_lim >= 1 {
        l[sym[0] as usize] = 1;
        l[sym[1] as usize] = 1;
        return;
    }
    // Stable insertion sort by ascending weight.
    for i in 1..n {
        let (sc, wc, lc) = (sym[i], ws[i], ls[i]);
        let mut j = i;
        while j > 0 && ws[j - 1] > wc {
            sym[j] = sym[j - 1];
            ws[j] = ws[j - 1];
            ls[j] = ls[j - 1];
            j -= 1;
        }
        sym[j] = sc;
        ws[j] = wc;
        ls[j] = lc;
    }
    // Exact closed forms for n == 3 and n == 4, with identical tie-breaking to package-merge.
    if n == 3 && min_lim >= 2 {
        l[sym[0] as usize] = 2;
        l[sym[1] as usize] = 2;
        l[sym[2] as usize] = 1;
        return;
    }
    if n == 4 && min_lim >= 3 {
        // `ws` is sorted ascending, so `ws[3] >= ws[1]` and `ws[3] - ws[1]` cannot underflow.
        if ws[0] < ws[3] - ws[1] {
            l[sym[0] as usize] = 3;
            l[sym[1] as usize] = 3;
            l[sym[2] as usize] = 2;
            l[sym[3] as usize] = 1;
        } else {
            l[sym[0] as usize] = 2;
            l[sym[1] as usize] = 2;
            l[sym[2] as usize] = 2;
            l[sym[3] as usize] = 2;
        }
        return;
    }
    // Fast O(n) two-queue Huffman (leaves win ties, matching package-merge's minimum-variance
    // tie-breaking). When every depth fits inside `ls[i]`, the unconstrained tree is identical
    // to package-merge and skips its O(max_lim * n) stack tables.
    if sum <= u32::MAX as u64 && min_lim >= 1 {
        #[inline(always)]
        fn pop_min(nf: &[u32; 47], n: usize, li: &mut usize, ih: &mut usize, ni: usize) -> usize {
            if *li < n && (*ih == ni || nf[*li] <= nf[*ih]) {
                let i = *li;
                *li += 1;
                i
            } else {
                let i = *ih;
                *ih += 1;
                i
            }
        }
        let mut nf = [0u32; 47];
        let mut par = [0u8; 47];
        for i in 0..n {
            nf[i] = ws[i] as u32;
        }
        let (mut li, mut ih, mut ni) = (0usize, n, n);
        for _ in 0..n - 1 {
            let a = pop_min(&nf, n, &mut li, &mut ih, ni);
            let b = pop_min(&nf, n, &mut li, &mut ih, ni);
            nf[ni] = nf[a] + nf[b];
            par[a] = ni as u8;
            par[b] = ni as u8;
            ni += 1;
        }
        let mut dep = [0u8; 47];
        for i in (0..ni - 1).rev() {
            dep[i] = dep[par[i] as usize] + 1;
        }
        if (0..n).all(|i| dep[i] <= ls[i]) {
            for i in 0..n {
                l[sym[i] as usize] = dep[i];
            }
            return;
        }
    }
    limited_lens_pm(n, max_lim, &sym[..n], w, lim, l);
}

#[cold]
#[inline(never)]
fn limited_lens_pm(n: usize, max_lim: u8, s: &[u8], w: &[u64], lim: &[u8], l: &mut [u8]) {
    // items holds the symbol of each item of a level, or -1 for a package of two items of the
    // level below. The selected items of a level are a prefix, and so are the items their
    // packages select below.
    let mut items = [[0i8; 48]; pivco::MAX_CODE_LEN + 1];
    let (mut prev, mut cur) = ([0u64; 48], [0u64; 48]);
    let mut np = 0;
    for lev in (1..=max_lim).rev() {
        let it = &mut items[lev as usize];
        let (mut nc, mut i, mut j) = (0, 0, 0);
        loop {
            while i < n && lim[s[i] as usize] < lev {
                i += 1;
            }
            if i < n && (j == np || w[s[i] as usize] <= prev[j]) {
                it[nc] = s[i] as i8;
                cur[nc] = w[s[i] as usize];
                nc += 1;
                i += 1;
            } else if j < np {
                it[nc] = -1;
                cur[nc] = prev[j];
                nc += 1;
                j += 1;
            } else {
                break;
            }
        }
        np = 0;
        for p in cur[..nc].as_chunks::<2>().0 {
            prev[np] = p[0] + p[1];
            np += 1;
        }
    }
    let (mut lev, mut k) = (1, 2 * n - 2);
    while k > 0 {
        let mut p = 0;
        for &x in &items[lev][..k] {
            if x < 0 {
                p += 1;
            } else {
                l[x as usize] += 1;
            }
        }
        k = 2 * p;
        lev += 1;
    }
}

/// What the dictionary builder takes of put to model what put does with dictionary tables: its
/// estimates of the overhead of a pivco block, and the new tables it builds (Go's `simdTable` as
/// `dict_build_tables.go` takes it).
pub(crate) mod model {
    use super::Table;

    /// The overhead of a pivco block that put estimates, and with fast_code.
    pub(crate) const BLOCK_BITS: usize = super::BLOCK_BITS;
    pub(crate) const FAST_BLOCK_BITS: usize = super::FAST_BLOCK_BITS;

    /// A new table of put: its code lengths, its mode, and the lengths it stores (code or class
    /// lengths, in nibbles).
    pub(crate) struct NewTable {
        pub(crate) lens: [u8; 256],
        pub(crate) mode: usize,
        pub(crate) bytes: Vec<u8>,
    }

    impl From<&Table> for NewTable {
        fn from(t: &Table) -> NewTable {
            NewTable {
                lens: t.lens,
                mode: t.mode,
                bytes: t.b[..t.n].to_vec(),
            }
        }
    }

    /// The table of the code lengths of h, the counts of values below syms, which must not all be
    /// 0, as put builds it.
    pub(crate) fn code(h: &[u64; 256], syms: usize) -> NewTable {
        let mut t = Table::default();
        t.set_code(h, syms);
        (&t).into()
    }

    /// The table of the class lengths of layout for h, the counts of values below syms, as put
    /// builds it.
    pub(crate) fn class(layout: usize, h: &[u64; 256], syms: usize) -> NewTable {
        let mut t = Table::default();
        t.set_class(layout, h, syms);
        (&t).into()
    }

    /// The nibbles that store the lengths l.
    pub(crate) fn nibbles(l: &[u8]) -> Vec<u8> {
        let mut b = vec![0; l.len().div_ceil(2)];
        super::pack_nibbles(&mut b, l);
        b
    }
}

#[cfg(test)]
mod opts_tests;
#[cfg(test)]
mod tests;
