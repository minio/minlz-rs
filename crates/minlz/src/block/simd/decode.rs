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

//! The SIMD block decoder, port of Go's `decode-simd.go` from `simdDecoder` on.
//! The operation loops are in [`super::exec`].

use core::cell::Cell;

use super::exec::{Tier, exec_exact, load64};
use super::{
    CLASS_LENS, CODE_BYTES, CODE_LENS, CURRENT, DELTA, DELTA_LENS, ESC, LAYOUTS, LITS, LL,
    MAX_CHUNK, MAX_CHUNKS, MAX_LEN, MAX_LIT_BLOCKS, OFF_TAB, OFFC, PAD, SLACK, STORED, TOK,
    expand_class_lens, hash_table_key, raw_table_eq, rvarint,
};
use crate::Error;
use crate::block::format::get_uvarint;
use crate::pivco;
use crate::xxh3::Hasher;

/// Shared direct-mapped decoder table cache slots across all 5 streams (power of two).
/// Streams like LITS and TOK carry far more distinct tables than ESC/LL, so sharing a single
/// direct-mapped table keyed by `(k, mode, raw)` yields higher hit rates for the same footprint.
///
/// The default is small enough to fit a Worker's memory budget (~2.5 MB); a thread decoding
/// long runs of blocks whose tables repeat can raise it with [`set_table_cache_slots`] (16384
/// slots, ~20 MB, measured ~5% faster decoding).
const DEC_CACHE_SLOTS_DEFAULT: usize = 2048;
/// The smallest cache [`set_table_cache_slots`] allows: an active slot per stream and slack.
const DEC_CACHE_SLOTS_MIN: usize = 64;
/// The largest cache [`set_table_cache_slots`] allows (~20 MB).
const DEC_CACHE_SLOTS_MAX: usize = 16384;

thread_local! {
    /// Cache slots the SIMD-block decoder keeps per thread, set by [`set_table_cache_slots`].
    static CACHE_SLOTS: Cell<usize> = const { Cell::new(DEC_CACHE_SLOTS_DEFAULT) };
}

/// The cache slots wanted on this thread; the default where thread-locals are unavailable.
fn cache_slots() -> usize {
    CACHE_SLOTS
        .try_with(Cell::get)
        .unwrap_or(DEC_CACHE_SLOTS_DEFAULT)
}

/// Sets the compiled-table cache slots for SIMD blocks decoded on this thread, and returns the
/// size in effect: `slots` rounded down to a power of two, clamped to
/// `[DEC_CACHE_SLOTS_MIN, DEC_CACHE_SLOTS_MAX]`. The next block decoded on the thread uses it.
pub(crate) fn set_table_cache_slots(slots: usize) -> usize {
    let s = slots.clamp(DEC_CACHE_SLOTS_MIN, DEC_CACHE_SLOTS_MAX);
    let n = s.next_power_of_two();
    let n = if n > s { n >> 1 } else { n };
    let _ = CACHE_SLOTS.try_with(|c| c.set(n));
    n
}

#[derive(Clone)]
struct TableSlot {
    /// Non-zero `(k << 3) | mode` when populated; 0 when empty (valid modes are >= 2).
    tag: u8,
    raw: [u8; 128],
    tab: pivco::DecodeTable,
    #[cfg(test)]
    full: pivco::Table,
}

impl Default for TableSlot {
    fn default() -> Self {
        TableSlot {
            tag: 0,
            raw: [0; 128],
            tab: pivco::DecodeTable::default(),
            #[cfg(test)]
            full: pivco::Table::default(),
        }
    }
}

/// The pivco decoder and the current table of each stream: what reading an entry needs.
pub(super) struct Tables {
    pv: pivco::Decoder,
    /// Shared direct-mapped cache across streams, allocated on the heap so it never touches
    /// the thread stack.
    cache: Box<[TableSlot]>,
    /// Active cache index into `cache` for each stream (`0..cache.len()`).
    cur: [usize; LITS + 1],
    have: [bool; LITS + 1],
}

impl Default for Tables {
    fn default() -> Self {
        Tables {
            pv: pivco::Decoder::default(),
            cache: vec![TableSlot::default(); cache_slots()].into_boxed_slice(),
            cur: [0; LITS + 1],
            have: [false; LITS + 1],
        }
    }
}

impl Tables {
    #[cfg(test)]
    pub(super) fn current(&self, k: usize) -> &pivco::Table {
        &self.cache[self.cur[k]].full
    }

    /// Reallocates the cache with `slots` empty slots, dropping the cached tables.
    fn resize(&mut self, slots: usize) {
        self.cache = vec![TableSlot::default(); slots].into_boxed_slice();
        self.cur = [0; LITS + 1];
        self.have = [false; LITS + 1];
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
}

thread_local! {
    static DECODERS: Cell<Option<Box<Decoder>>> = const { Cell::new(None) };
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
    let mut s = DECODERS
        .try_with(Cell::take)
        .ok()
        .flatten()
        .unwrap_or_else(|| Box::new(Decoder::new()));
    s.tier = Tier::current();
    let want = cache_slots();
    if s.t.cache.len() != want {
        s.t.resize(want);
    }
    if hash {
        s.h.reset();
    }
    let ok = s.decode(dst, block, hash).is_some();
    let sum = if hash { s.h.sum64() } else { 0 };
    let _ = DECODERS.try_with(|c| c.set(Some(s)));
    if !ok {
        return Err(Error::Corrupt("invalid SIMD block"));
    }
    Ok(sum)
}

impl Decoder {
    #[cold]
    #[inline(never)]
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

    /// Decodes block into dst, and adds dst to the hasher if hash.
    pub(super) fn decode(&mut self, dst: &mut [u8], block: &[u8], hash: bool) -> Option<()> {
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
        let mut lr = self.literals(&body[lz..body.len() - n], dst.len())?;
        // The first operation has literals, so offset 0 only occurs as a delta reference at
        // position 0.
        dst[0] = 0;
        let mut st = [0, 0, 1, 0];
        if lz > 0 {
            self.ops(dst, body, lz, limit, &mut st, &mut lr, hash)?;
        }
        if !lr.recs.is_empty() {
            self.lits
                .fill(&mut self.t, &mut lr, 0, usize::MAX, dst.len())?;
        }
        let (d, l, n_lits) = (st[0], st[1], self.lits.n);
        if n_lits == 0 || lr.pos != lr.end || d + n_lits - l != dst.len() {
            return None;
        }
        self.lits.copy_stored(lr.body, l, n_lits);
        dst[d..].copy_from_slice(&self.lits.buf[l..n_lits]);
        if hash {
            // ops added dst[..d].
            self.h.write(&dst[d..]);
        }
        Some(())
    }

    /// Starts the literal section sec of a block of size bytes, and returns the reader of its
    /// literal blocks.
    pub(super) fn literals<'a>(&mut self, sec: &'a [u8], size: usize) -> Option<Reader<'a>> {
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
        })
    }

    /// Runs the chunks of the LZ section `body[..end]`, with the literal blocks of lr.
    /// It adds the output of each chunk to the hasher if hash.
    #[allow(clippy::too_many_arguments)]
    fn ops(
        &mut self,
        dst: &mut [u8],
        body: &[u8],
        end: usize,
        limit: usize,
        st: &mut [usize; 4],
        lr: &mut Reader,
        hash: bool,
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
        };
        let tier = self.tier;
        let mut i = 0;
        while let Some((&flags, recs)) = r.recs.split_first() {
            r.recs = recs;
            if flags & 0xf0 != 0 || i == MAX_CHUNKS {
                return None;
            }
            let (n_tok, v) = self.t.stream(&mut r, TOK, 1, limit, &mut self.tok)?;
            let tok = v.unwrap_or(&self.tok[..]);
            let (mut out, n_lit, n_off, mut n_esc, ok) = tok_stats(tier, &tok[..n_tok]);
            if !ok || i == 0 && tok[0] & 2 == 0 {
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
            let sum_esc = if n_esc == 0 {
                0
            } else {
                ll_stats(tier, &esc[..n_esc]).0
            };
            out += sum_ll + sum_esc;
            let (e, m) = get_uvarint(r.recs)?;
            let nb = bits.div_ceil(8);
            if e != (nb as u64) << 3 || nb > r.end - r.pos || st[0] + out > dst.len() || out < n_tok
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
                bits,
                delta: flags & 1 != 0,
                flat: flags & 2 != 0,
            };
            r.pos += nb;
            debug_assert!(c.readable() && self.lits.buf.len() >= dst.len() + PAD);
            // Each literal escape adds at most 255; the escapes of long matches can add far more.
            let need = sum_ll + sum_esc.min(255 * n_ll_esc);
            if st[1] + need > self.lits.n {
                self.lits.fill(&mut self.t, lr, st[1], need, dst.len())?;
            }
            let (lits, at) = self.lits.chunk_lits(lr.body, st[1], st[1] + need);
            let d = st[0];
            st[1] -= at;
            // SAFETY: the tier comes from Tier::current, the stats above counted c's streams and
            // out, and lits is readable PAD bytes past the literals used: they never pass need
            // literals, nor the output position.
            unsafe { c.run(tier, dst, lits, out, st) };
            st[1] += at;
            // Chunks only use more literals than are decoded once the literal blocks run out.
            if st[3] != 0 || st[1] > self.lits.n {
                return None;
            }
            if hash {
                // The output before st[0] is final: the loops only write past it.
                self.h.write(&dst[d..st[0]]);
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
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
        {
            use core::arch::wasm32::{i8x16_splat, v128_store};
            debug_assert_eq!(PAD, 64);
            assert!(self.n + PAD <= self.buf.len());
            let z = i8x16_splat(0);
            // SAFETY: checked `self.n + 64 <= self.buf.len()`.
            unsafe {
                let p = self.buf.as_mut_ptr().add(self.n);
                v128_store(p.cast(), z);
                v128_store(p.add(16).cast(), z);
                v128_store(p.add(32).cast(), z);
                v128_store(p.add(48).cast(), z);
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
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
        match mode {
            STORED => return (size >= lo && size <= hi).then_some((size, Some(data))),
            CURRENT if !self.have[k] => return None,
            CURRENT => {}
            CODE_LENS | CLASS_LENS | DELTA_LENS => {
                if mode == DELTA_LENS && k != LITS {
                    return None;
                }
                let t = self.set_table(k, mode, r.recs)?;
                r.recs = &r.recs[t..];
            }
            _ => return None,
        }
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
        self.pv
            .decode_slim(&mut buf[..n], data, &self.cache[self.cur[k]].tab)
            .ok()?;
        Some((n, None))
    }

    /// Reads a new table for stream k from b and returns its size.
    pub(super) fn set_table(&mut self, k: usize, mode: usize, b: &[u8]) -> Option<usize> {
        let n = if mode == CODE_LENS {
            CODE_BYTES[k]
        } else if k == TOK {
            11
        } else {
            LAYOUTS[if mode == DELTA_LENS { DELTA } else { k }]
                .n
                .div_ceil(2)
        };
        let raw = b.get(..n)?;
        // Fast path: shared direct-mapped cache hit skips nibble unpacking, layout expansion,
        // validation, and table building. `slot.tag != 0` iff `slot.tab.valid()`.
        let tag = ((k as u8) << 3) | (mode as u8);
        let mask = self.cache.len() - 1;
        let mut slot_idx = hash_table_key(tag as usize, raw) & mask;
        let slot = &self.cache[slot_idx];
        if slot.tag == tag && raw_table_eq(&slot.raw, raw) {
            debug_assert!(slot.tab.valid());
            self.cur[k] = slot_idx;
            self.have[k] = true;
            return Some(n);
        }
        // On a miss, avoid clobbering any other stream's currently active table slot.
        while (0..=LITS).any(|j| j != k && self.have[j] && self.cur[j] == slot_idx) {
            slot_idx = (slot_idx + 1) & mask;
            let s = &self.cache[slot_idx];
            if s.tag == tag && raw_table_eq(&s.raw, raw) {
                debug_assert!(s.tab.valid());
                self.cur[k] = slot_idx;
                self.have[k] = true;
                return Some(n);
            }
        }

        let mut lens = [0u8; 256];
        if mode == CODE_LENS {
            unpack(&mut lens, raw);
            if (k == LL || k == OFFC) && lens[0] != 0 {
                return None;
            }
        } else if k == TOK {
            let mut g = [0u8; 22];
            unpack(&mut g, raw);
            if !complete(&g[..14]) || !complete(&g[14..18]) || !complete(&g[18..]) {
                return None;
            }
            let grp = &LAYOUTS[TOK];
            for ml in 0..34 {
                let gl = g[grp.class[ml] as usize];
                if gl != 0 {
                    let base = gl + grp.inlen[ml];
                    let fl = &g[14 + 4 * (ml >> 5)..18 + 4 * (ml >> 5)];
                    let dst = &mut lens[ml << 2..(ml << 2) + 4];
                    for j in 0..4 {
                        let f = fl[j];
                        dst[j] = (base + f) & ((f + 15) >> 4).wrapping_neg();
                    }
                }
            }
        } else {
            let lay = &LAYOUTS[if mode == DELTA_LENS { DELTA } else { k }];
            let mut cl = [0u8; 32];
            if lay.n & 1 != 0 && raw[n - 1] >> 4 != 0 {
                return None;
            }
            unpack(&mut cl, raw);
            expand_class_lens(lay, &cl, 2 * CODE_BYTES[k.min(LITS)], &mut lens);
        }
        let slot = &mut self.cache[slot_idx];
        if slot.tab.set_lengths_simd(&lens).is_err() {
            slot.tag = 0;
            return None;
        }
        #[cfg(test)]
        if slot.full.set_lengths_simd(&lens).is_err() {
            slot.tag = 0;
            return None;
        }
        slot.tag = tag;
        slot.raw[..n].copy_from_slice(raw);
        self.cur[k] = slot_idx;
        self.have[k] = true;
        Some(n)
    }
}

/// Splits each byte of b into two nibbles of l, low nibble first.
fn unpack(l: &mut [u8], b: &[u8]) {
    let mut i = 0;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::{
            i8x16_shuffle, u8x16_splat, u16x8_shr, v128_and, v128_load, v128_store,
        };
        let m = u8x16_splat(0x0f);
        let (lp, bp) = (l.as_mut_ptr(), b.as_ptr());
        // SAFETY: i + 16 <= b.len() and 2 * (i + 16) <= l.len().
        unsafe {
            while i + 16 <= b.len() && 2 * i + 32 <= l.len() {
                let v = v128_load(bp.add(i).cast());
                let lo = v128_and(v, m);
                let hi = v128_and(u16x8_shr(v, 4), m);
                let out0 =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lo, hi);
                let out1 =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        lo, hi,
                    );
                v128_store(lp.add(2 * i).cast(), out0);
                v128_store(lp.add(2 * i + 16).cast(), out1);
                i += 16;
            }
        }
    }
    while i < b.len() {
        let v = b[i];
        l[2 * i] = v & 15;
        l[2 * i + 1] = v >> 4;
        i += 1;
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
