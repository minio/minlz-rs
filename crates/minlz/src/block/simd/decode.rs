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

//! The SIMD block decoder, port of Go's `decode-simd.go` from `simdDecoder` on, with the blocks
//! of types 2 and 4 that use a dictionary (`SPEC_DICT.md` 2).
//! The operation loops are in [`super::exec`].

use core::cell::Cell;

use super::exec::{Book, Tier, UNLIMITED, exec_ent, exec_exact, load64};
use super::{
    CLASS_LENS, CODE_BYTES, CODE_LENS, CURRENT, DELTA, DELTA_LENS, ESC, LAYOUTS, LITS, LL,
    MAX_CHUNK, MAX_CHUNKS, MAX_LEN, MAX_LIT_BLOCKS, OFF_TAB, OFFC, PAD, SLACK, STORED, TOK,
    TOK4_LAYOUT, rvarint, simd_header_of,
};
use crate::Error;
use crate::block::format::get_uvarint;
use crate::dict::{Dict, DictBlock, DictTables, DictTag, MAX_ENTRY, SIMD_PHRASE_BLOCK_TYPE};
use crate::pivco;
use crate::xxh3::Hasher;

/// The pivco decoder and the current table of each stream: what reading an entry needs.
#[derive(Default)]
pub(super) struct Tables {
    pv: pivco::Decoder,
    pub(super) tab: [pivco::Table; LITS + 1],
    have: [bool; LITS + 1],
    /// Token tables of the block have the range of blocks of type 4 (`SPEC_DICT.md` 2.4).
    pub(super) tok4: bool,
}

/// What a block decodes with besides itself (Go's `dict`, `ent` and `cont` of `simdDecoder`):
/// the dictionary of a block of type 2 or 4 (`SPEC_DICT.md` 2.1).
#[derive(Clone, Copy)]
pub(super) struct Ctx<'a> {
    /// The block uses a dictionary, which relaxes the rules of its first operation and of its
    /// literal section.
    pub(super) dict: bool,
    /// The size of the content: the position of the first byte of the output.
    pub(super) base: usize,
    /// The repeat offset the block starts with.
    pub(super) rep: usize,
    /// The content and [`PAD`](crate::dict::PAD) readable bytes after it, if it is not empty
    /// and stays in place: dst then holds only the output, which starts at position base.
    pub(super) cont: Option<&'a [u8]>,
    pub(super) tabs: Option<&'a DictTables>,
    /// The phrase book of a block of type 4.
    pub(super) book: Option<Book<'a>>,
}

impl Ctx<'static> {
    /// A block of type 1.
    pub(super) const NONE: Self = Ctx {
        dict: false,
        base: 0,
        rep: 1,
        cont: None,
        tabs: None,
        book: None,
    };
}

impl Ctx<'_> {
    /// The position of `dst[0]`: the size of the content if it stays in place, else 0.
    pub(super) fn o(&self) -> usize {
        if self.cont.is_some() { self.base } else { 0 }
    }
}

/// The literals of a block decoded so far, `buf[..n]`. `buf` holds every literal of the block
/// and [`PAD`] bytes; the bytes after the literals are those of earlier blocks, except the
/// [`PAD`] bytes that [`Lits::fill`] zeroes. Stored literal blocks stay in the literal section
/// until a chunk needs them copied to `buf` (see [`Lits::chunk_lits`]).
#[derive(Default)]
pub(super) struct Lits {
    pub(super) buf: Vec<u8>,
    pub(super) n: usize,
    /// The literal blocks decoded so far.
    blocks: usize,
    /// The runs of stored literal blocks. Runs before `run` are read.
    stored: Vec<LitRun>,
    run: usize,
}

/// A run of consecutive stored literal blocks (Go `simdLitRun`): the literals at to at + n,
/// stored at `sec[off..off + n]` of the literal section sec.
#[derive(Clone, Copy)]
struct LitRun {
    at: usize,
    off: usize,
    n: usize,
}

/// Decodes SIMD blocks (Go `simdDecoder`). It keeps its buffers between blocks: a thread
/// decodes with a cached one, so decoding does not allocate after warmup.
pub(super) struct Decoder {
    pub(super) tier: Tier,
    pub(super) t: Tables,
    pub(super) lits: Lits,
    tok: Box<[u8]>,
    ll: Box<[u8]>,
    offc: Box<[u8]>,
    esc: Box<[u8]>,
    h: Hasher,
}

/// The streams of a chunk (Go `simdChunk`). The stream slices stay readable past their values
/// (see the [memory rules](super::exec)): decoded streams have at least [`PAD`] bytes after
/// them, and stored streams run to the end of the block.
pub(super) struct Chunk<'a> {
    pub(super) tok: &'a [u8],
    pub(super) ll: &'a [u8],
    pub(super) offc: &'a [u8],
    pub(super) esc: &'a [u8],
    pub(super) raw: &'a [u8],
    pub(super) n_tok: usize,
    pub(super) n_ll: usize,
    pub(super) n_off: usize,
    pub(super) n_esc: usize,
    /// The raw bits of the offsets and, in blocks of type 4, of the entry numbers. Only chunks
    /// without entries split by them ([`Chunk::split`]).
    pub(super) bits: usize,
    pub(super) delta: bool,
    /// flat is set for chunks with the no-overlap flag. Their offsets are raised to the match
    /// length or 32, so copying 32 bytes at a time needs no overlap test. Longer matches can
    /// still overlap their output.
    pub(super) flat: bool,
}

/// Reads stream entries from recs, and their data from `body[pos..end]` (Go `simdReader`).
pub(super) struct Reader<'a> {
    pub(super) recs: &'a [u8],
    body: &'a [u8],
    pub(super) pos: usize,
    pub(super) end: usize,
    /// The dictionary tables that entries may select (`SPEC_DICT.md` 2.3).
    tabs: Option<&'a DictTables>,
}

thread_local! {
    static DECODERS: Cell<Option<Box<Decoder>>> = const { Cell::new(None) };
    static SCRATCH: Cell<Scratch> = const {
        Cell::new(Scratch {
            buf: Vec::new(),
            dict: None,
        })
    };
}

#[cfg(any(test, fuzzing))]
thread_local! {
    /// Makes [`decode_dict_at`] decode in place (true) or after the content (false), as Go's
    /// `dictDecodePlace` does for tests.
    pub(crate) static FORCE_PLACE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// The buffer of a thread that [`decode_dict_at`] decodes blocks into after the content: the
/// content of dict, which blocks never write, and the output of the last block.
#[derive(Default)]
struct Scratch {
    buf: Vec<u8>,
    dict: Option<DictTag>,
}

/// Decodes a SIMD block, from its flags byte, into dst, which must have the decoded size
/// (Go `decodeSIMD`). [`simd_header`](super::simd_header) returns both, and blocks must come
/// from it: only it checks the flags byte for reserved bits and chunk limit value 7.
pub(crate) fn decode_simd(dst: &mut [u8], block: &[u8]) -> Result<(), Error> {
    decode_simd_hash(dst, block, false).map(|_| ())
}

/// Is [`decode_simd`], which with hash also returns the XXH3 hash of dst (Go `decodeSIMDHash`).
/// It hashes the output of each chunk as soon as the chunk has run, while it is still in cache:
/// hashing a large block after decoding it reads it back from memory.
/// On error, dst may hold literals of earlier blocks, which the cached decoder keeps, so callers
/// must not expose it.
pub(crate) fn decode_simd_hash(dst: &mut [u8], block: &[u8], hash: bool) -> Result<u64, Error> {
    decode_with(dst, block, hash, &Ctx::NONE)
}

/// Decodes a SIMD block that uses the dictionary d (Go `decodeSIMDDict`): of type 2, or of type 4
/// if phrases. block is the block from its flags byte, as
/// [`simd_header_of`](super::simd_header_of) returns it with dict set, which checks the header
/// rules of `SPEC_DICT.md` 2.2 but for the content plus the decoded size, which callers check.
///
/// Positions count from the start of the content (`SPEC_DICT.md` 2.1):
/// - Contiguous (not `in_place`), as stream readers decode: dst is `[content | output]`.
///   `dst[..cl]` must hold the content of d, and the decoded size is `dst.len() - cl`.
/// - In place: dst is the output, and copies that reach before it read the content in d.
///
/// It never writes the content. With hash, it returns the XXH3 hash of the output alone, else 0.
/// It returns [`Error::Corrupt`] for an invalid block, or one of type 4 when d has no phrase book.
/// On error, the output may hold literals of earlier blocks, so callers must not expose it.
pub(crate) fn decode_simd_dict(
    dst: &mut [u8],
    block: &[u8],
    d: &Dict,
    phrases: bool,
    in_place: bool,
    hash: bool,
) -> Result<u64, Error> {
    let book = d.phrases().map(|p| p.book());
    decode_simd_dict_from(
        dst,
        block,
        d,
        phrases,
        in_place,
        hash,
        d.content().padded(),
        book,
    )
}

/// Is [`decode_simd_dict`] with the content of d, and [`PAD`](crate::dict::PAD) bytes after it,
/// read from cont, and the phrase book from book, copies of those of d that tests place against
/// guard pages (Go `testDictAt`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_simd_dict_at(
    dst: &mut [u8],
    block: &[u8],
    d: &Dict,
    phrases: bool,
    in_place: bool,
    hash: bool,
    cont: &[u8],
    book: Option<&[u8]>,
) -> Result<u64, Error> {
    assert!(cont.len() == d.content().padded().len());
    decode_simd_dict_from(dst, block, d, phrases, in_place, hash, cont, book)
}

/// Is [`decode_simd_dict`] with the content of d, and the bytes after it, read from cont, and
/// the phrase book from book: those of d or copies of them.
#[allow(clippy::too_many_arguments)]
fn decode_simd_dict_from(
    dst: &mut [u8],
    block: &[u8],
    d: &Dict,
    phrases: bool,
    in_place: bool,
    hash: bool,
    cont: &[u8],
    book: Option<&[u8]>,
) -> Result<u64, Error> {
    let book = match (phrases, d.phrases(), book) {
        (false, ..) => None,
        (true, Some(p), Some(b)) => Some(Book::at(p, b)),
        _ => {
            return Err(Error::Corrupt(
                "block uses a phrase book the dictionary lacks",
            ));
        }
    };
    let cl = d.content_size();
    let cx = Ctx {
        dict: true,
        base: cl,
        rep: d.repeat(),
        cont: (in_place && cl > 0).then_some(cont),
        tabs: d.tables(),
        book,
    };
    decode_with(dst, block, hash, &cx)
}

/// Decodes blk, a SIMD block of type 2 or 4 of d, into dst from start, keeping `dst[..start]`,
/// all dst keeps on error (Go `(*Dict).decodeSIMD`).
///
/// Small blocks decode in place, the others after the content in the thread's scratch buffer,
/// from which their output is copied: see [`in_place`].
pub(crate) fn decode_dict_at(
    dst: &mut Vec<u8>,
    start: usize,
    d: &Dict,
    blk: &DictBlock,
) -> Result<(), Error> {
    let (size, typ, block) =
        simd_header_of(blk.header, true).inspect_err(|_| dst.truncate(start))?;
    let phrases = typ == SIMD_PHRASE_BLOCK_TYPE;
    let cl = d.content_size();
    let mut s = SCRATCH.try_with(Cell::take).unwrap_or_default();
    let cached = s.dict.as_ref().is_some_and(|t| d.is(t));
    let res = if in_place(size, cl, cached) {
        decode_simd_dict(
            super::output(dst, start, size),
            block,
            d,
            phrases,
            true,
            false,
        )
    } else {
        if !cached {
            s.buf.clear();
            s.buf.extend_from_slice(d.content().bytes());
            s.dict = Some(d.tag());
        }
        s.buf.resize(cl + size, 0);
        decode_simd_dict(&mut s.buf, block, d, phrases, false, false).inspect(|_| {
            dst.truncate(start);
            dst.extend_from_slice(&s.buf[cl..]);
        })
    };
    let _ = SCRATCH.try_with(|c| c.set(s));
    res.map(|_| ()).inspect_err(|_| dst.truncate(start))
}

/// Reports whether [`decode_dict_at`] decodes a block of size bytes with a content of cl bytes in
/// place, with cached set if the scratch buffer holds the content. Copies cost more in place, so
/// larger blocks decode after the content, from Go's thresholds (`(*Dict).decodeSIMD`): from
/// cl/4 on with AVX-512, which has no relocating loops and runs the AVX2 ones in place, and from
/// cl/2 on otherwise. After the content they cost a copy of the output, and of the content when
/// the scratch buffer holds another, so with the content cached they always decode there. To be
/// timed. Without content, both are the same, and in place saves the copy.
fn in_place(size: usize, cl: usize, cached: bool) -> bool {
    #[cfg(any(test, fuzzing))]
    if let Some(p) = FORCE_PLACE.get() {
        return p;
    }
    let lim = match Tier::current() {
        Tier::Avx512 | Tier::Avx512Esc => cl / 4,
        _ => cl / 2,
    };
    cl == 0 || !cached && size < lim
}

/// Decodes block into dst with what cx gives, with the decoder of this thread, which keeps its
/// buffers between blocks.
fn decode_with(dst: &mut [u8], block: &[u8], hash: bool, cx: &Ctx) -> Result<u64, Error> {
    let mut s = DECODERS
        .try_with(Cell::take)
        .ok()
        .flatten()
        .unwrap_or_else(|| Box::new(Decoder::new()));
    s.tier = Tier::current();
    if hash {
        s.h.reset();
    }
    let ok = s.decode(dst, block, hash, cx).is_some();
    let sum = if hash { s.h.sum64() } else { 0 };
    let _ = DECODERS.try_with(|c| c.set(Some(s)));
    if !ok {
        return Err(Error::Corrupt("invalid SIMD block"));
    }
    Ok(sum)
}

impl Decoder {
    pub(super) fn new() -> Self {
        let buf = |n| vec![0u8; n].into_boxed_slice();
        Decoder {
            tier: Tier::Go,
            t: Tables::default(),
            lits: Lits::default(),
            tok: buf(MAX_CHUNK + PAD),
            ll: buf(MAX_CHUNK + PAD),
            offc: buf(MAX_CHUNK + PAD),
            esc: buf(2 * MAX_CHUNK + PAD),
            h: Hasher::new(),
        }
    }

    /// Decodes block into dst with what cx gives, and adds the output to the hasher if hash.
    /// Position p is `dst[p - cx.cont.len()]`: with the content in place, dst starts at the
    /// output, otherwise at the content.
    pub(super) fn decode(
        &mut self,
        dst: &mut [u8],
        block: &[u8],
        hash: bool,
        cx: &Ctx,
    ) -> Option<()> {
        #[cfg(any(test, fuzzing))]
        if let Some(t) = super::exec::forced_pivco() {
            self.t.pv.set_tier(t);
        }
        let limit = (1024 << (block[0] & 7)).min(MAX_CHUNK);
        let body = &block[1..];
        let (lz, n) = rvarint(body)?;
        if lz > (body.len() - n) as u64 {
            return None;
        }
        let lz = lz as usize;
        let o = cx.o();
        let size = (dst.len() + o).checked_sub(cx.base).filter(|&s| s > 0)?;
        // The entry loops read up to PAD bytes past the content in place.
        assert!(
            cx.cont
                .is_none_or(|c| o > 0 && c.len() >= o + crate::dict::PAD)
        );
        self.t.tok4 = cx.book.is_some();
        let mut lr = self.literals(&body[lz..body.len() - n], size, cx.tabs)?;
        // Offset 0 only occurs at position 0, as the delta reference of literals, which is 0.
        // With a content, no operation starts there, and dst[0] is the content's.
        if cx.base == 0 {
            dst[0] = 0;
        }
        let mut st = [cx.base, 0, cx.rep, 0];
        if lz > 0 {
            self.ops(dst, body, lz, limit, size, &mut st, &mut lr, hash, cx)?;
        }
        if !lr.recs.is_empty() {
            self.lits.fill(&mut self.t, &mut lr, 0, usize::MAX, size)?;
        }
        let (d, l, n_lits) = (st[0], st[1], self.lits.n);
        // Blocks with a dictionary may have no literal blocks (SPEC_DICT.md 2.1).
        if n_lits == 0 && !cx.dict || lr.pos != lr.end || d + n_lits - l != o + dst.len() {
            return None;
        }
        self.lits.copy_stored(lr.body, l, n_lits);
        dst[d - o..].copy_from_slice(&self.lits.buf[l..n_lits]);
        if hash {
            // ops added the output before d.
            self.h.write(&dst[d - o..]);
        }
        Some(())
    }

    /// Starts the literal section sec of a block of size bytes, whose entries may select the
    /// dictionary tables tabs, and returns the reader of its literal blocks.
    pub(super) fn literals<'a>(
        &mut self,
        sec: &'a [u8],
        size: usize,
        tabs: Option<&'a DictTables>,
    ) -> Option<Reader<'a>> {
        self.t.have = Default::default();
        let (t, n) = rvarint(sec)?;
        if t > (sec.len() - n) as u64 {
            return None;
        }
        let end = sec.len() - n - t as usize;
        if self.lits.buf.len() < size + PAD {
            self.lits.buf = vec![0; size + PAD];
        }
        (self.lits.n, self.lits.blocks, self.lits.run) = (0, 0, 0);
        self.lits.stored.clear();
        Some(Reader {
            recs: &sec[end..sec.len() - n],
            body: sec,
            pos: 0,
            end,
            tabs,
        })
    }

    /// Runs the chunks of the LZ section `body[..end]` of a block of size bytes, with the literal
    /// blocks of lr and what cx gives. It adds the output of each chunk to the hasher if hash.
    #[allow(clippy::too_many_arguments)]
    fn ops(
        &mut self,
        dst: &mut [u8],
        body: &[u8],
        end: usize,
        limit: usize,
        size: usize,
        st: &mut [usize; 4],
        lr: &mut Reader,
        hash: bool,
        cx: &Ctx,
    ) -> Option<()> {
        let (t, n) = rvarint(&body[..end])?;
        if t > (end - n) as u64 {
            return None;
        }
        let t = t as usize;
        let mut r = Reader {
            recs: &body[end - n - t..end - n],
            body,
            pos: 0,
            end: end - n - t,
            tabs: cx.tabs,
        };
        let tier = self.tier;
        // Position p is dst[p - o].
        let o = cx.o();
        let mut i = 0;
        while let Some((&flags, recs)) = r.recs.split_first() {
            r.recs = recs;
            if flags & 0xf0 != 0 || i == MAX_CHUNKS {
                return None;
            }
            let (n_tok, v) = self.t.stream(&mut r, TOK, 1, limit, &mut self.tok)?;
            let tok = v.unwrap_or(&self.tok[..]);
            // Tokens above 135 copy entries, which only blocks of type 4 have.
            let (mut out, n_lit, n_off, mut n_esc, n_ent, ent_bits, ok) = if cx.book.is_some() {
                ent_stats(tier, &tok[..n_tok])
            } else {
                let (out, n_lit, n_off, n_esc, ok) = tok_stats(tier, &tok[..n_tok]);
                (out, n_lit, n_off, n_esc, 0, 0, ok)
            };
            // Only blocks with a dictionary may start with an operation without literals
            // (SPEC_DICT.md 2.1). Without content, the fast loops' stores past such operations at
            // position 0 could overwrite the 0 there that the delta references of a later
            // operation at position 0 read, so the chunk runs exactly.
            let exact = st[0] == 0 && tok[0] & 2 == 0;
            if !ok || exact && !cx.dict {
                return None;
            }
            let (n_ll, v) = self.t.stream(&mut r, LL, n_lit, n_lit, &mut self.ll)?;
            let ll = v.unwrap_or(&self.ll[..]);
            let (sum_ll, n_ll_esc, ok) = ll_stats(tier, &ll[..n_lit]);
            if !ok {
                return None;
            }
            let (_, v) = self.t.stream(&mut r, OFFC, n_off, n_off, &mut self.offc)?;
            let offc = v.unwrap_or(&self.offc[..]);
            let (bits, ok) = off_stats(tier, &offc[..n_off]);
            if !ok {
                return None;
            }
            n_esc += n_ll_esc;
            let (_, v) = self.t.stream(&mut r, ESC, n_esc, n_esc, &mut self.esc)?;
            let esc = v.unwrap_or(&self.esc[..]);
            // Escapes may be any value, so only their sum is used.
            let (sum_esc, _, _) = ll_stats(tier, &esc[..n_esc]);
            out += sum_ll + sum_esc;
            let (e, m) = get_uvarint(r.recs)?;
            // Entry numbers are raw bits too. Entries only add output, so out is exact without
            // them (SPEC_DICT.md 2.4).
            let nb = (bits + ent_bits).div_ceil(8);
            if e != (nb as u64) << 3
                || nb > r.end - r.pos
                || st[0] + out > o + dst.len()
                || out < n_tok && n_ent == 0
            {
                return None;
            }
            r.recs = &r.recs[m..];
            let c = Chunk {
                tok,
                ll,
                offc,
                esc,
                raw: &body[r.pos..],
                n_tok,
                n_ll,
                n_off,
                n_esc,
                bits: bits + ent_bits,
                delta: flags & 1 != 0,
                flat: flags & 2 != 0,
            };
            r.pos += nb;
            debug_assert!(c.readable() && self.lits.buf.len() >= size + PAD);
            // Each literal escape adds at most 255; the escapes of long matches can add far more.
            let need = sum_ll + sum_esc.min(255 * n_ll_esc);
            if st[1] + need > self.lits.n {
                self.lits.fill(&mut self.t, lr, st[1], need, size)?;
            }
            let (lits, at) = self.lits.chunk_lits(lr.body, st[1], st[1] + need);
            let d = st[0];
            st[1] -= at;
            if n_ent > 0 || o > 0 {
                // SAFETY: as for c.run below; run_ent checks the output against dst itself.
                unsafe { c.run_ent(tier, dst, cx, lits, out, n_ent, st) };
            } else if exact {
                exec_exact(dst, lits, &c, 0, n_tok, [0; 4], st);
            } else {
                // SAFETY: the tier comes from Tier::current, the stats above counted c's streams
                // and out, and lits is readable PAD bytes past the literals used: they never pass
                // need literals, nor the output position.
                unsafe { c.run(tier, dst, lits, out, st) };
            }
            st[1] += at;
            // Chunks only use more literals than are decoded once the literal blocks run out.
            // Only now is the output of a chunk with entries known.
            if st[3] != 0 || st[1] > self.lits.n || st[0] - d < n_tok {
                return None;
            }
            if hash {
                // The output before st[0] is final: the loops only write past it.
                self.h.write(&dst[d - o..st[0] - o]);
            }
            i += 1;
        }
        (r.pos == r.end).then_some(())
    }
}

impl Lits {
    /// Decodes literal blocks of r until need literals follow position l, or none are left.
    /// Decoding them just before the chunk that reads them keeps them in cache.
    pub(super) fn fill(
        &mut self,
        t: &mut Tables,
        r: &mut Reader,
        l: usize,
        need: usize,
        size: usize,
    ) -> Option<()> {
        while !r.recs.is_empty() && self.n - l < need {
            if self.blocks == MAX_LIT_BLOCKS {
                return None;
            }
            self.blocks += 1;
            let (n, pos) = (self.n, r.pos);
            let hi = pivco::MAX_BLOCK_SIZE.min(size - n);
            let (nv, v) = t.stream(r, LITS, 1, hi, &mut self.buf[n..])?;
            if v.is_some() {
                // Literal blocks are stored back to back, so stored blocks in a row are one run.
                let open = self.stored.len() > self.run;
                match self.stored.last_mut() {
                    Some(k) if open && k.off + k.n == pos => k.n += nv,
                    _ => self.stored.push(LitRun {
                        at: n,
                        off: pos,
                        n: nv,
                    }),
                }
            }
            self.n += nv;
        }
        // The loops read up to SLACK bytes past the literals of a chunk.
        self.buf[self.n..self.n + PAD].fill(0);
        Some(())
    }

    /// Returns the literals for a chunk that reads literals a to b, and the position of their
    /// first literal (Go `chunkLits`). A run of stored literal blocks is read in place from the
    /// literal section sec when it holds a to b and sec holds [`PAD`] bytes after them, at least
    /// the [`SLACK`] bytes the loops read past the literals. Otherwise the stored literals read
    /// are copied to `buf`.
    pub(super) fn chunk_lits<'s>(
        &'s mut self,
        sec: &'s [u8],
        a: usize,
        b: usize,
    ) -> (&'s [u8], usize) {
        while self.stored.get(self.run).is_some_and(|r| r.at + r.n <= a) {
            self.run += 1;
        }
        if let Some(&r) = self.stored.get(self.run)
            && r.at <= a
            && b <= r.at + r.n
            && r.off + (b - r.at) + PAD <= sec.len()
        {
            return (&sec[r.off..], r.at);
        }
        self.copy_stored(sec, a, b + PAD);
        (&self.buf, 0)
    }

    /// Copies the stored literals from position a to b of the literal section sec to `buf` (Go
    /// `copyStored`).
    pub(super) fn copy_stored(&mut self, sec: &[u8], a: usize, b: usize) {
        for r in &self.stored[self.run..] {
            if r.at >= b {
                break;
            }
            let (from, to) = (r.at.max(a), (r.at + r.n).min(b));
            if from < to {
                let s = r.off + (from - r.at);
                self.buf[from..to].copy_from_slice(&sec[s..s + (to - from)]);
            }
        }
    }
}

impl Tables {
    /// Reads the entry of stream k, which must have lo to hi values, and returns their number
    /// and, for a stored entry, the values: the data from the entry on, readable to the end of
    /// the section. Coded values are decoded into buf.
    pub(super) fn stream<'a>(
        &mut self,
        r: &mut Reader<'a>,
        k: usize,
        lo: usize,
        hi: usize,
        buf: &mut [u8],
    ) -> Option<(usize, Option<&'a [u8]>)> {
        let (e, m) = get_uvarint(r.recs)?;
        if e >> 3 > (r.end - r.pos) as u64 {
            return None;
        }
        r.recs = &r.recs[m..];
        let (size, mode) = ((e >> 3) as usize, (e & 7) as usize);
        let data = &r.body[r.pos..];
        r.pos += size;
        let dt = match mode {
            STORED => return (size >= lo && size <= hi).then_some((size, Some(data))),
            CURRENT if !self.have[k] => return None,
            CURRENT => None,
            CODE_LENS | CLASS_LENS | DELTA_LENS if mode != DELTA_LENS || k == LITS => {
                let t = self.set_table(k, mode, r.recs)?;
                r.recs = &r.recs[t..];
                None
            }
            // The other modes select a dictionary table, which doesn't become current
            // (SPEC_DICT.md 2.3).
            _ => Some(r.tabs?.select(k, mode)?),
        };
        // Only tokens and literal blocks store their number of values; lo == hi for the others.
        let (mut n, mut data) = (lo, &data[..size]);
        if k == TOK || k == LITS {
            if size < 2 {
                return None;
            }
            n = u16::from_le_bytes([data[0], data[1]]) as usize;
            data = &data[2..];
            if n < lo || n > hi {
                return None;
            }
        }
        let t = dt.unwrap_or(&self.tab[k]);
        self.pv.decode(&mut buf[..n], data, t).ok()?;
        Some((n, None))
    }

    /// Reads a new table for stream k from b and returns its size.
    pub(super) fn set_table(&mut self, k: usize, mode: usize, b: &[u8]) -> Option<usize> {
        let mut lens = [0u8; 256];
        let n = table_lens(k, mode, b, k == TOK && self.tok4, &mut lens)?;
        self.tab[k].set_lengths(&lens).ok()?;
        self.have[k] = true;
        Some(n)
    }
}

/// Reads a table of stream k in mode (2-4) from b to lens, which must be zero, and returns its
/// size (Go `simdTableLens`). With tok4, tokens have the range of blocks of type 4, 0-199
/// (`SPEC_DICT.md` 2.4). [`pivco::Table::set_lengths`] makes the remaining checks: lengths up to
/// 11 that form a complete code.
pub(crate) fn table_lens(
    k: usize,
    mode: usize,
    b: &[u8],
    tok4: bool,
    lens: &mut [u8; 256],
) -> Option<usize> {
    let vals = if tok4 {
        200
    } else {
        2 * CODE_BYTES[k.min(LITS)]
    };
    let n = if mode == CODE_LENS {
        let n = vals / 2;
        unpack(lens, b.get(..n)?);
        if (k == LL || k == OFFC) && lens[0] != 0 {
            return None;
        }
        // Entry tokens with bit 0 set have no code.
        if tok4 && lens[137..200].iter().step_by(2).any(|&l| l != 0) {
            return None;
        }
        n
    } else if tok4 {
        // 18 groups, then the flag codes of match length codes 0-31, 32-33 and of entries.
        let mut g = [0u8; 30];
        let n = g.len() / 2;
        unpack(&mut g, b.get(..n)?);
        if !complete(&g[..18])
            || !complete(&g[18..22])
            || !complete(&g[22..26])
            || !complete(&g[26..])
            || g[27] | g[29] != 0
        {
            return None;
        }
        let grp = &TOK4_LAYOUT;
        for (v, l) in lens[..vals].iter_mut().enumerate() {
            let ml = v >> 2;
            // The flag code of codes 0-31, 32-33 and 34-49.
            let f = g[18 + 4 * ((ml >> 5) + ((ml + 30) >> 6)) + (v & 3)];
            let gl = g[grp.class[ml] as usize];
            *l = (gl + grp.inlen[ml] + f)
                & ((gl + 15) >> 4).wrapping_neg()
                & ((f + 15) >> 4).wrapping_neg();
        }
        n
    } else if k == TOK {
        let mut g = [0u8; 22];
        let n = g.len() / 2;
        unpack(&mut g, b.get(..n)?);
        if !complete(&g[..14]) || !complete(&g[14..18]) || !complete(&g[18..]) {
            return None;
        }
        let grp = &LAYOUTS[TOK];
        for (v, l) in lens[..136].iter_mut().enumerate() {
            let ml = v >> 2;
            let (gl, f) = (g[grp.class[ml] as usize], g[14 + 4 * (v >> 7) + (v & 3)]);
            *l = (gl + grp.inlen[ml] + f)
                & ((gl + 15) >> 4).wrapping_neg()
                & ((f + 15) >> 4).wrapping_neg();
        }
        n
    } else {
        let lay = &LAYOUTS[if mode == DELTA_LENS { DELTA } else { k }];
        // Class 0xff, outside the stream's range, has length 0.
        let mut cl = [0u8; 256];
        let n = lay.n.div_ceil(2);
        if b.len() < n || lay.n & 1 != 0 && b[n - 1] >> 4 != 0 {
            return None;
        }
        unpack(&mut cl, &b[..n]);
        // Branch-free: which classes have codes is data. x+15 has bit 4 set unless x is 0.
        for (v, &c) in lay.class[..vals].iter().enumerate() {
            let x = cl[c as usize];
            lens[v] = (x + lay.inlen[v]) & ((x + 15) >> 4).wrapping_neg();
        }
        n
    };
    // Lengths are at most 22, a class length of 15 plus an in-class length of up to 7, so
    // adding 15 to a byte doesn't carry out of it, and the sum of 8 lengths fits a byte.
    // used misses lengths above 16, but set_lengths rejects any length above 11.
    let (mut used, mut sum) = (0, 0);
    for i in (0..vals).step_by(8) {
        let x = load64(lens, i);
        used += ((x + 0x0f0f0f0f0f0f0f0f) & 0x1010101010101010).count_ones();
        sum += x.wrapping_mul(0x0101010101010101) >> 56;
    }
    // pivco accepts any length for a lone value.
    (used != 1 || sum == 1).then_some(n)
}

/// Splits each byte of b into two nibbles of l, low nibble first.
fn unpack(l: &mut [u8], b: &[u8]) {
    for (i, &v) in b.iter().enumerate() {
        l[2 * i] = v & 15;
        l[2 * i + 1] = v >> 4;
    }
}

/// Reports whether the lengths l, up to 15, form a complete code (Go `simdComplete`).
pub(super) fn complete(l: &[u8]) -> bool {
    let k: usize = l.iter().filter(|&&v| v != 0).map(|&v| 1 << (15 - v)).sum();
    k == 1 << 15
}

const LO: u64 = 0x0101010101010101;
const LO7: u64 = 0x7f7f7f7f7f7f7f7f;
const HI: u64 = 0x8080808080808080;

/// Returns the summed match length codes of tok, and the number of operations with literals,
/// with new offsets and with escaped matches. ok is false for tokens above 135
/// (Go `simdTokStats`).
pub(super) fn tok_stats(tier: Tier, tok: &[u8]) -> (usize, usize, usize, usize, bool) {
    let (mut out, mut n_lit, mut n_rep, mut n_esc, mut i, ok) = tier.tok_stats_asm(tok);
    let mut bad = if ok { 0 } else { HI };
    while i + 8 <= tok.len() {
        let x = load64(tok, i);
        n_lit += (x & (LO << 1)).count_ones() as usize;
        n_rep += (x & LO).count_ones() as usize;
        // Match length code 33 is 132-135: bits 7 and 2.
        n_esc += (x & (x << 5) & HI).count_ones() as usize;
        bad |= x & ((x & 0x7878787878787878) + 0x7878787878787878);
        let y = (x >> 2) & 0x3f3f3f3f3f3f3f3f;
        let y = (y & 0x00ff00ff00ff00ff) + ((y >> 8) & 0x00ff00ff00ff00ff);
        out += (y.wrapping_mul(0x0001000100010001) >> 48) as usize;
        i += 8;
    }
    for &t in &tok[i..] {
        out += (t >> 2) as usize;
        n_lit += ((t >> 1) & 1) as usize;
        n_rep += (t & 1) as usize;
        n_esc += ((t >> 7) & (t >> 2) & 1) as usize;
        bad |= t as u64 & ((t as u64 & 0x78) + 0x78);
    }
    (out, n_lit, tok.len() - n_rep, n_esc, bad & HI == 0)
}

/// Is `tok_stats` for the tokens of a block of type 4, 0-199, whose match length codes 34-49
/// copy entries (`SPEC_DICT.md` 2.4, Go `simdEntStats`). It also returns the number of entries,
/// and the raw bits of their numbers. out doesn't count the entries. ok is false for tokens above
/// 199, and for entries with bit 0 set; the counts are only meaningful if ok.
pub(super) fn ent_stats(
    tier: Tier,
    tok: &[u8],
) -> (usize, usize, usize, usize, usize, usize, bool) {
    let (mut out, mut n_lit, mut n_off, mut n_esc, mut n_ent, mut bits, i, ok) =
        tier.ent_stats_asm(tok);
    let mut bad = usize::from(!ok);
    for c in tok[i..].chunks(64) {
        // The fields of 64 tokens don't carry into each other.
        let acc: u64 = c.iter().map(|&t| ENT_TAB[t as usize]).sum();
        out += (acc & 0xfff) as usize;
        n_lit += (acc >> 12 & 0x7f) as usize;
        n_off += (acc >> 19 & 0x7f) as usize;
        n_esc += (acc >> 26 & 0x7f) as usize;
        n_ent += (acc >> 33 & 0x7f) as usize;
        bits += (acc >> 40 & 0x3ff) as usize;
        bad += (acc >> 50 & 0x7f) as usize;
    }
    (out, n_lit, n_off, n_esc, n_ent, bits, bad == 0)
}

/// What each token adds to the results of [`ent_stats`] (Go `simdEntTab`), in fields of 12 bits
/// for out, 7 bits for the operations with literals, new offsets, escapes and entries, 10 bits
/// for the raw bits of entries and 7 bits for bad tokens.
static ENT_TAB: [u64; 256] = {
    let mut tab = [0u64; 256];
    let mut t = 0;
    while t < 256 {
        let ml = t >> 2;
        let mut v = ((t >> 1 & 1) as u64) << 12;
        if t > 199 || ml > 33 && t & 1 != 0 {
            v |= 1 << 50;
        } else if ml > 33 {
            v |= 1 << 33 | ((ml - 34) as u64) << 40;
        } else {
            v |= ml as u64 | ((t & 1 ^ 1) as u64) << 19;
            if ml == MAX_LEN + 1 {
                v |= 1 << 26;
            }
        }
        tab[t] = v;
        t += 1;
    }
    tab
};

/// Returns the sum of the literal lengths ll, and the number of escapes.
/// ok is false for lengths outside 1-33 (Go `simdLLStats`).
pub(super) fn ll_stats(tier: Tier, ll: &[u8]) -> (usize, usize, bool) {
    let (mut sum, mut n_esc, mut i, ok) = tier.ll_stats_asm(ll);
    let mut bad = if ok { 0 } else { HI };
    while i + 8 <= ll.len() {
        let x = load64(ll, i);
        let z = x ^ 0x2121212121212121;
        n_esc += (!(((z & LO7) + LO7) | z) & HI).count_ones() as usize;
        bad |= !(((x & LO7) + LO7) | x) | ((x & LO7) + 0x5e5e5e5e5e5e5e5e) | x;
        let y = (x & 0x00ff00ff00ff00ff) + ((x >> 8) & 0x00ff00ff00ff00ff);
        sum += (y.wrapping_mul(0x0001000100010001) >> 48) as usize;
        i += 8;
    }
    for &v in &ll[i..] {
        sum += v as usize;
        if v as usize == MAX_LEN + 1 {
            n_esc += 1;
        }
        if v.wrapping_sub(1) as usize > MAX_LEN {
            bad = HI;
        }
    }
    (sum, n_esc, bad & HI == 0)
}

/// Returns the number of raw bits of the offset symbols offc.
/// ok is false for symbols outside 1-175 (Go `simdOffStats`).
pub(super) fn off_stats(tier: Tier, offc: &[u8]) -> (usize, bool) {
    let (mut n, mut i, ok) = tier.off_stats_asm(offc);
    let mut bad = if ok { 0 } else { HI };
    while i + 8 <= offc.len() {
        let x = load64(offc, i);
        // Zero bytes, and bytes of 176 and above.
        bad |= !(((x & LO7) + LO7) | x) | (x & ((x & LO7) + 0x5050505050505050));
        // The raw bits of symbol s are max(s>>3 - 1, 0).
        let y = (x >> 3) & 0x1f1f1f1f1f1f1f1f;
        n += (y.wrapping_mul(0x0101010101010101) >> 56) as usize;
        n -= ((((y & LO7) + LO7) | y) & HI).count_ones() as usize;
        i += 8;
    }
    for &s in &offc[i..] {
        n += (OFF_TAB[s as usize] >> 24) as usize;
        if s.wrapping_sub(1) >= 175 {
            bad = HI;
        }
    }
    (n, bad & HI == 0)
}

impl Chunk<'_> {
    /// Executes the operations of c, which output out bytes.
    ///
    /// # Safety
    ///
    /// tier comes from [`Tier::best`] or [`Tier::tiers`], c's counts and out are what its
    /// tokens read and output (as `tok_stats`, `ll_stats` and `off_stats` count them), and lits
    /// is readable [`SLACK`] bytes past the literals they use.
    pub(super) unsafe fn run(
        &self,
        tier: Tier,
        dst: &mut [u8],
        lits: &[u8],
        out: usize,
        st: &mut [usize; 4],
    ) {
        let (mut k, mut cur) = (self.n_tok, [self.n_ll, self.n_off, self.n_esc, self.bits]);
        let end = st[0] + out;
        if end + SLACK > dst.len() {
            (k, cur) = self.split(end, dst.len());
        }
        if !self.flat {
            if k > 0 {
                // SAFETY: the caller's (see # Safety); the split keeps rule 1.
                unsafe { tier.exec(dst, lits, self, k, st) };
            }
        } else if k > 0 {
            // Before position MAX_LEN, clamping can still make a match overlap, or a delta
            // reference repeat.
            let (mut k0, mut cur0) = (0, [0; 4]);
            if st[0] < MAX_LEN {
                (k0, cur0) = self.head(st[0], k);
                exec_exact(dst, lits, self, 0, k0, [0; 4], st);
            }
            if k > k0 {
                // SAFETY: as for tier.exec.
                unsafe { tier.exec_flat(dst, lits, self, k0, k, cur0, st) };
            }
        }
        debug_assert!(k == 0 || st[0] + SLACK <= dst.len());
        if k < self.n_tok {
            exec_exact(dst, lits, self, k, self.n_tok, cur, st);
        }
    }

    /// Runs the operations of c, which output out bytes besides its n_ent entries, in a block of
    /// type 4, or in a block whose content stays in place (Go `runEnt`): the entry loops of
    /// tier run the operations that end far enough before the end of the output, and
    /// [`exec_ent`] the others. Returns how many the entry loops ran.
    ///
    /// # Safety
    ///
    /// tier comes from [`Tier::best`] or [`Tier::tiers`], c's counts, out and n_ent are what its
    /// tokens read and output (as `ent_stats` or `tok_stats`, `ll_stats` and `off_stats` count
    /// them for chunks they pass), and lits is readable [`SLACK`] bytes past the literals they
    /// use. The output may end anywhere: entries make it known only as they run.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_ent(
        &self,
        tier: Tier,
        dst: &mut [u8],
        cx: &Ctx,
        lits: &[u8],
        out: usize,
        n_ent: usize,
        st: &mut [usize; 4],
    ) -> usize {
        let n = self.n_tok;
        let (mut k, mut cur, mut asm) = (0, [0; 4], 0);
        let (end, chunk_end) = (cx.o() + dst.len(), st[0] + out);
        // Before position MAX_LEN, clamping can still make a match overlap in chunks with the
        // no-overlap flag. Without content, the 0 at position 0 that delta references read must
        // stay until an operation outputs it, while the loops store past operations without
        // output.
        let head = if self.flat { MAX_LEN } else { 1 };
        if st[0] < head {
            (k, cur) = exec_ent(dst, cx, lits, self, 0, n, cur, head, st);
        }
        if k < n && st[3] == 0 {
            if n_ent == 0 {
                // The output of each operation is known, so the loops run all but the last few,
                // which end SLACK bytes before dst.
                let (kk, curk) = self.split(chunk_end, end);
                // SAFETY: the caller's (see # Safety), and operations k to kk end SLACK bytes
                // before dst.
                if kk > k
                    && unsafe { tier.exec_ent_asm(dst, cx, lits, self, k, kk, cur, UNLIMITED, st) }
                        == kk
                {
                    (asm, k, cur) = (kk - k, kk, curk);
                }
            } else {
                // Entries add up to 64 bytes each.
                let lim = if chunk_end + SLACK + MAX_ENTRY * n_ent <= end {
                    UNLIMITED
                } else {
                    end
                };
                // SAFETY: the caller's; the loops stop before writing at end, or the chunk's
                // output ends SLACK bytes before it.
                let kk = unsafe { tier.exec_ent_asm(dst, cx, lits, self, k, n, cur, lim, st) };
                if kk > k {
                    if kk < n {
                        cur = self.advance(tier, k, kk, cur);
                    }
                    (asm, k) = (kk - k, kk);
                }
            }
        }
        if k < n && st[3] == 0 {
            exec_ent(dst, cx, lits, self, k, n, cur, usize::MAX, st);
        }
        asm
    }

    /// Returns the stream positions after operations k to kk of c, from the positions cur
    /// before them (Go `advance`).
    fn advance(&self, tier: Tier, k: usize, kk: usize, cur: [usize; 4]) -> [usize; 4] {
        let (_, n_lit, n_off, n_esc, _, bits, _) = ent_stats(tier, &self.tok[k..kk]);
        let (li, oi) = (cur[0] + n_lit, cur[1] + n_off);
        let (_, ll_esc, _) = ll_stats(tier, &self.ll[cur[0]..li]);
        let (ob, _) = off_stats(tier, &self.offc[cur[1]..oi]);
        [li, oi, cur[2] + n_esc + ll_esc, cur[3] + ob + bits]
    }

    /// Returns how many of the first k operations start before position [`MAX_LEN`], with the
    /// chunk starting at output position d, and the stream positions after them.
    pub(super) fn head(&self, mut d: usize, k: usize) -> (usize, [usize; 4]) {
        let (mut li, mut oi, mut gi, mut pos, mut n) = (0, 0, 0, 0, 0);
        while n < k && d < MAX_LEN {
            let t = self.tok[n];
            if t & 2 != 0 {
                let mut ll = self.ll[li] as usize;
                li += 1;
                if ll > MAX_LEN {
                    ll += self.esc[gi] as usize;
                    gi += 1;
                }
                d += ll;
            }
            let mut ml = (t >> 2) as usize;
            if ml > MAX_LEN {
                ml += self.esc[gi] as usize;
                gi += 1;
            }
            if t & 1 == 0 {
                pos += (OFF_TAB[self.offc[oi] as usize] >> 24) as usize;
                oi += 1;
            }
            d += ml;
            n += 1;
        }
        (n, [li, oi, gi, pos])
    }

    /// Returns how many operations of c end at least [`SLACK`] bytes before limit, and the
    /// stream positions after them. end is the output position after c.
    pub(super) fn split(&self, mut end: usize, limit: usize) -> (usize, [usize; 4]) {
        let (mut li, mut oi, mut gi, mut pos) = (self.n_ll, self.n_off, self.n_esc, self.bits);
        let mut k = self.n_tok;
        while k > 0 && end + SLACK > limit {
            k -= 1;
            let t = self.tok[k];
            let mut n = (t >> 2) as usize;
            // The match escape follows the literal length escape.
            if n > MAX_LEN {
                gi -= 1;
                n += self.esc[gi] as usize;
            }
            if t & 2 != 0 {
                li -= 1;
                let mut ll = self.ll[li] as usize;
                if ll > MAX_LEN {
                    gi -= 1;
                    ll += self.esc[gi] as usize;
                }
                n += ll;
            }
            if t & 1 == 0 {
                oi -= 1;
                pos -= (OFF_TAB[self.offc[oi] as usize] >> 24) as usize;
            }
            end -= n;
        }
        (k, [li, oi, gi, pos])
    }
}
