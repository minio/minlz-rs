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

use super::kernel::{KIND_BOTH, KIND_FLAT, KIND_FULL, KIND_LEAF_LEFT, R2S_LEN, Rec};
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
use super::kernel::{load64, store64};
use super::{ERR_CODE_LEN, ERR_KRAFT, ERR_NO_SYMBOLS, Error, MAX_CODE_LEN};

/// Code lengths and the coding tree derived from them. The tree is a pure function of the
/// lengths, so encoder and decoder agree on it.
///
/// The default value is invalid. A built Table may be cloned and shared by many Encoders
/// and Decoders.
#[derive(Clone, Debug)]
pub struct Table {
    pub(super) lens: [u8; 256],
    /// Symbol to rank; 0xFF for unused symbols when nranks < 256.
    pub(super) s2r: [u8; 256],
    /// Rank to symbol, zero padded.
    pub(super) r2s: [u8; R2S_LEN],
    /// Pre-order schedule.
    pub(super) sched: [Rec; 255],
    /// 0 for an invalid table.
    pub(super) nsched: u16,
    /// Leaves; 2 for a single-symbol table.
    pub(super) nranks: u16,
}

impl Default for Table {
    fn default() -> Self {
        Table {
            lens: [0; 256],
            s2r: [0; 256],
            r2s: [0; R2S_LEN],
            sched: [Rec::default(); 255],
            nsched: 0,
            nranks: 0,
        }
    }
}

/// Slim decode-only table: omits `lens` and `s2r` (512 bytes) that decode never reads, so
/// cached decode tables take ~1.1 KB instead of ~1.6 KB and skip filling `s2r`.
#[derive(Clone)]
pub(crate) struct DecodeTable {
    pub(super) r2s: [u8; R2S_LEN],
    pub(super) sched: [Rec; 255],
    pub(super) nsched: u16,
    pub(super) nranks: u16,
}

impl Default for DecodeTable {
    fn default() -> Self {
        DecodeTable {
            r2s: [0; R2S_LEN],
            sched: [Rec::default(); 255],
            nsched: 0,
            nranks: 0,
        }
    }
}

impl DecodeTable {
    /// Reports whether the table is built.
    #[inline]
    pub(crate) fn valid(&self) -> bool {
        self.nsched != 0
    }

    /// Builds a decode-only table for SIMD blocks, where a lone used symbol must have length 1.
    pub(crate) fn set_lengths_simd(&mut self, lens: &[u8; 256]) -> Result<(), Error> {
        self.nsched = 0;
        if any_len_ge_16(lens) {
            return Err(ERR_CODE_LEN);
        }
        build_core(
            &mut self.r2s,
            &mut self.sched,
            &mut self.nsched,
            &mut self.nranks,
            None,
            lens,
            true,
        )
    }
}

/// 2^bit same-length symbols under one subtree root at depth.
#[derive(Clone, Copy, Default)]
struct Chunk {
    depth: u8,
    bit: u8,
    idx: u8,
}

/// An internal node of the build walk, waiting for its right child.
#[derive(Clone, Copy, Default)]
struct Open {
    this: usize,
    lrank: usize,
    rrec: usize,
    rrank: usize,
    depth: u8,
    right: bool,
}

/// Reports whether any byte in `lens` has a high nibble set (`>= 16`).
#[inline(always)]
fn any_len_ge_16(lens: &[u8; 256]) -> bool {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::{u8x16_splat, v128_and, v128_any_true, v128_load, v128_or};
        let p = lens.as_ptr();
        // SAFETY: lens has 256 bytes = 16 * 16 bytes.
        unsafe {
            let mut acc = v128_load(p.cast());
            for i in 1..16 {
                acc = v128_or(acc, v128_load(p.add(16 * i).cast()));
            }
            v128_any_true(v128_and(acc, u8x16_splat(0xF0)))
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    {
        let or = lens
            .as_chunks::<8>()
            .0
            .iter()
            .fold(0, |a, c| a | load64(c, 0));
        or & 0xF0F0F0F0F0F0F0F0 != 0
    }
}

/// Returns one more than the index of the last 8-symbol word of `l` with a nonzero length
/// (1..=32). Top segments with no symbols are never counted or placed.
fn last_length_word(l: &[u8; 256]) -> usize {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::{i8x16_bitmask, i8x16_eq, i8x16_splat, v128_load};
        let p = l.as_ptr();
        let zero = i8x16_splat(0);
        // SAFETY: each load reads 16 of the 256 bytes of `l`.
        unsafe {
            for c in (0..16).rev() {
                let eq = i8x16_bitmask(i8x16_eq(v128_load(p.add(16 * c).cast()), zero)) as u32;
                if eq != 0xFFFF {
                    let top = 31 - ((!eq) & 0xFFFF).leading_zeros() as usize;
                    return ((16 * c + top) >> 3) + 1;
                }
            }
        }
        1
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    {
        let mut q = 32;
        while q > 1 && load64(l, 8 * q - 8) == 0 {
            q -= 1;
        }
        q
    }
}

impl Table {
    /// Builds the table from code lengths, which must be 0..=[`MAX_CODE_LEN`] and form a
    /// complete prefix code. A lone used symbol may have any length 1..=MAX_CODE_LEN.
    /// On error the table is invalid.
    pub fn set_lengths(&mut self, lens: &[u8; 256]) -> Result<(), Error> {
        // Neighboring blocks often share a code-length table; the schedule is a pure function
        // of `lens`, so a 256-byte compare skips rebuilding it.
        if self.nsched != 0 && self.lens == *lens {
            return Ok(());
        }
        self.nsched = 0;
        // build reads lengths as 4 bits.
        if any_len_ge_16(lens) {
            return Err(ERR_CODE_LEN);
        }
        self.lens = *lens;
        build_core(
            &mut self.r2s,
            &mut self.sched,
            &mut self.nsched,
            &mut self.nranks,
            Some(&mut self.s2r),
            &self.lens,
            false,
        )
    }

    /// Builds a full table for SIMD blocks (lone used symbol must have length 1).
    #[cfg(test)]
    pub(crate) fn set_lengths_simd(&mut self, lens: &[u8; 256]) -> Result<(), Error> {
        self.nsched = 0;
        if any_len_ge_16(lens) {
            return Err(ERR_CODE_LEN);
        }
        self.lens = *lens;
        build_core(
            &mut self.r2s,
            &mut self.sched,
            &mut self.nsched,
            &mut self.nranks,
            Some(&mut self.s2r),
            &self.lens,
            true,
        )
    }

    /// Reports whether the table is built.
    #[inline]
    pub fn valid(&self) -> bool {
        self.nsched != 0
    }

    /// Returns the code lengths.
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pub fn lens(&self) -> &[u8; 256] {
        &self.lens
    }

    /// Returns the schedule records.
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pub fn recs(&self) -> &[Rec] {
        &self.sched[..usize::from(self.nsched)]
    }

    /// Returns the zero padded rank-to-symbol table.
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pub fn r2s(&self) -> &[u8; R2S_LEN] {
        &self.r2s
    }

    /// Returns the symbol-to-rank table; 0xFF for unused symbols when there are fewer
    /// than 256 ranks.
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pub fn s2r(&self) -> &[u8; 256] {
        &self.s2r
    }

    /// Returns the number of ranks (leaves); 2 for a single-symbol table.
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pub fn nranks(&self) -> usize {
        usize::from(self.nranks)
    }

    /// Returns the encoded size of a block with `h`, the counts of symbols 0 to h.len()-1,
    /// at most 256, which must sum to 1..=[`MAX_BLOCK_SIZE`](super::MAX_BLOCK_SIZE).
    /// It returns `None` if the table is not built or a counted symbol has no code.
    pub fn block_size(&self, h: &[u64]) -> Option<usize> {
        if !self.valid() {
            return None;
        }
        assert!(h.len() <= 256, "pivco: histogram length exceeds 256");
        // Every record codes a range of ranks, so prefix sums of the rank counts give the
        // symbol count of each node. Counts sum to at most MAX_BLOCK_SIZE (65535), so u32
        // halves the stack zeroing and uses 32-bit arithmetic on wasm32.
        let nr = usize::from(self.nranks);
        let mut cum = [0u32; 257];
        let (lens, s2r) = (&self.lens[..h.len()], &self.s2r[..h.len()]);
        for (s, &f) in h.iter().enumerate() {
            if f != 0 {
                if lens[s] == 0 {
                    return None;
                }
                cum[usize::from(s2r[s]) + 1] += f as u32;
            }
        }
        let c = &mut cum[..nr + 1];
        for r in 1..c.len() {
            c[r] += c[r - 1];
        }
        Some(self.node_size(c, 0, 0, nr))
    }

    /// Returns the size of the regions the encoder walk writes for record rec, which codes
    /// the ranks lo..hi-1. Loops down `KIND_LEAF_LEFT` spines and right children.
    fn node_size(&self, cum: &[u32], mut rec: usize, mut lo: usize, hi: usize) -> usize {
        let mut total = 0usize;
        loop {
            let n = (cum[hi] - cum[lo]) as usize;
            if n == 0 {
                return total;
            }
            let r = self.sched[rec];
            let bm = (n + 7) >> 3;
            match r.kind() {
                KIND_FLAT => return total + ((n * usize::from(r.flat_depth()) + 7) >> 3),
                KIND_BOTH => return total + bm,
                KIND_LEAF_LEFT => {
                    total += 2 + bm;
                    rec += 1;
                    lo += 1;
                }
                _ => {
                    let mid = usize::from(r.param) + 1;
                    total += 2 + bm;
                    if cum[mid] != cum[lo] {
                        total += self.node_size(cum, rec + 1, lo, mid);
                    }
                    rec += usize::from(r.right);
                    lo = mid;
                }
            }
        }
    }
}

/// Ports upstream `pivco_build_decode_core` and the tail of `pivco_build_codec_table`
/// (`src/huffman_table.c`) on the lengths `l`, which must all be below 16.
/// Fills `s2r` when `s2r_opt` is `Some`; requires length 1 for a lone symbol when `single_len1`.
fn build_core(
    r2s: &mut [u8; R2S_LEN],
    sched: &mut [Rec; 255],
    nsched: &mut u16,
    nranks: &mut u16,
    mut s2r_opt: Option<&mut [u8; 256]>,
    l: &[u8; 256],
    single_len1: bool,
) -> Result<(), Error> {
    // Symbols are counted and placed in 8 interleaved segments of the symbol range (C
    // uses 4 quarters): neighboring symbols often share a length, and every counter or
    // cursor update waits for the previous one of its segment and length.
    // The segments only span the symbols up to the last 8 with a length: small alphabets
    // leave the rest 0, and symbols of length 0 are never placed.
    let q = last_length_word(l);
    let mut h = [[0u8; 16]; 8];
    for i in 0..q {
        h[0][usize::from(l[i] & 15)] += 1;
        h[1][usize::from(l[q + i] & 15)] += 1;
        h[2][usize::from(l[2 * q + i] & 15)] += 1;
        h[3][usize::from(l[3 * q + i] & 15)] += 1;
        h[4][usize::from(l[4 * q + i] & 15)] += 1;
        h[5][usize::from(l[5 * q + i] & 15)] += 1;
        h[6][usize::from(l[6 * q + i] & 15)] += 1;
        h[7][usize::from(l[7 * q + i] & 15)] += 1;
    }
    // The symbols past the segments have length 0.
    h[0][0] = h[0][0].wrapping_add((256 - 8 * q) as u8);
    let mut count = [0u16; 16];
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::{
            i16x8_add, u16x8_extend_high_u8x16, u16x8_extend_low_u8x16, v128_load, v128_store,
        };
        let hp = h.as_ptr().cast::<u8>();
        // SAFETY: `h` is 8 * 16 bytes; `count` is 16 * 2 bytes (2 v128s).
        unsafe {
            let mut lo = u16x8_extend_low_u8x16(v128_load(hp.cast()));
            let mut hi = u16x8_extend_high_u8x16(v128_load(hp.cast()));
            for s in 1..8 {
                let v = v128_load(hp.add(16 * s).cast());
                lo = i16x8_add(lo, u16x8_extend_low_u8x16(v));
                hi = i16x8_add(hi, u16x8_extend_high_u8x16(v));
            }
            v128_store(count.as_mut_ptr().cast(), lo);
            v128_store(count.as_mut_ptr().add(8).cast(), hi);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    for (ln, slot) in count.iter_mut().enumerate() {
        *slot = h.iter().map(|s| u16::from(s[ln])).sum();
    }
    let mut base = [0u8; 16]; // first item of each length
    let (mut n, mut kraft) = (0usize, 0usize);
    for ln in 1..=MAX_CODE_LEN {
        let c = usize::from(count[ln]);
        base[ln] = n as u8;
        n += c;
        kraft += c << (MAX_CODE_LEN - ln);
    }
    if count[12] | count[13] | count[14] | count[15] != 0 {
        return Err(ERR_CODE_LEN); // lengths 12..15
    }
    if n == 0 {
        return Err(ERR_NO_SYMBOLS);
    }
    if n == 1 {
        if single_len1 && count[1] != 1 {
            return Err(ERR_CODE_LEN);
        }
        let s = l[..8 * q].iter().position(|&v| v != 0).unwrap_or(0) as u8;
        if let Some(s2r) = s2r_opt.as_deref_mut() {
            *s2r = [0xFF; 256];
            s2r[usize::from(s)] = 0;
            *r2s = [0; R2S_LEN];
        } else {
            r2s[..64].fill(0);
        }
        sched[0] = Rec {
            op: KIND_BOTH,
            param: 0,
            right: 0,
        };
        r2s[..2].fill(s);
        (*nranks, *nsched) = (2, 1);
        return Ok(());
    }
    if kraft != 1 << MAX_CODE_LEN {
        return Err(ERR_KRAFT);
    }
    // Cursors into items: per length in ascending symbol order, unused symbols last.
    // Segment k's cursors are base plus the counts of segments 0..k-1, added bytewise. A
    // cursor only reaches 256, and carries into the next length's, when no symbol from
    // segment k on has its length and none is longer, so only unused cursors go wrong.
    // Lane 0 sums zero counts only, of segments 0 to 6 and the symbols past the segments
    // (at most 256 - q); the zero cursors are set apart.
    let mut cur = [[0u8; 16]; 8];
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::{i8x16_add, v128_load, v128_store};
        base[0] = n as u8;
        // SAFETY: `base` is `[u8; 16]`.
        let mut b = unsafe { v128_load(base.as_ptr().cast()) };
        for (c, hk) in cur.iter_mut().zip(&h) {
            // SAFETY: `c` and `hk` are `[u8; 16]`.
            unsafe {
                v128_store(c.as_mut_ptr().cast(), b);
                b = i8x16_add(b, v128_load(hk.as_ptr().cast()));
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    {
        let (mut b0, mut b1, mut z) = (load64(&base, 0), load64(&base, 8), n as u8);
        for (c, hk) in cur.iter_mut().zip(&h) {
            store64(c, 0, b0);
            store64(c, 8, b1);
            c[0] = z;
            z = z.wrapping_add(hk[0]);
            b0 = b0.wrapping_add(load64(hk, 0));
            b1 = b1.wrapping_add(load64(hk, 8));
        }
    }
    let mut items = [0u8; 256];
    for i in 0..q {
        let ln = |s: usize| usize::from(l[s * q + i] & 15);
        let (a, b, c, d) = (ln(0), ln(1), ln(2), ln(3));
        // One load per cursor: the compiler would reload it after the items store.
        let (pa, pb, pc, pd) = (cur[0][a], cur[1][b], cur[2][c], cur[3][d]);
        items[usize::from(pa)] = i as u8;
        items[usize::from(pb)] = (q + i) as u8;
        items[usize::from(pc)] = (2 * q + i) as u8;
        items[usize::from(pd)] = (3 * q + i) as u8;
        cur[0][a] = pa.wrapping_add(1);
        cur[1][b] = pb.wrapping_add(1);
        cur[2][c] = pc.wrapping_add(1);
        cur[3][d] = pd.wrapping_add(1);
        let (a, b, c, d) = (ln(4), ln(5), ln(6), ln(7));
        let (pa, pb, pc, pd) = (cur[4][a], cur[5][b], cur[6][c], cur[7][d]);
        items[usize::from(pa)] = (4 * q + i) as u8;
        items[usize::from(pb)] = (5 * q + i) as u8;
        items[usize::from(pc)] = (6 * q + i) as u8;
        items[usize::from(pd)] = (7 * q + i) as u8;
        cur[4][a] = pa.wrapping_add(1);
        cur[5][b] = pb.wrapping_add(1);
        cur[6][c] = pc.wrapping_add(1);
        cur[7][d] = pd.wrapping_add(1);
    }

    if let Some(s2r) = s2r_opt.as_deref_mut() {
        *s2r = [0xFF; 256];
    }

    // Each length splits into chunks by the set bits of its count, largest first,
    // taking that length's symbols in order. A count of at most 256 has at most 8 set bits.
    let mut chunks = [Chunk::default(); MAX_CODE_LEN * 8];
    let (mut nc, mut idx) = (0, 0usize);
    for ln in 1..=MAX_CODE_LEN as u8 {
        let mut c = count[usize::from(ln)];
        while c != 0 {
            let b = (15 - c.leading_zeros()) as u8;
            let d = if b > 0 { ln - b } else { ln };
            chunks[nc] = Chunk {
                depth: d,
                bit: b,
                idx: idx as u8,
            };
            nc += 1;
            idx += 1 << b;
            c &= !(1 << b);
        }
    }
    // Stable sort by depth; generation order is already nearly sorted.
    for i in 1..nc {
        let x = chunks[i];
        let mut j = i;
        while j > 0 && chunks[j - 1].depth > x.depth {
            chunks[j] = chunks[j - 1];
            j -= 1;
        }
        chunks[j] = x;
    }

    // C dc_gen as a loop: a pre-order walk over the depth-sorted chunks, where each
    // open internal node waits on the stack for its right child. A complete code
    // guarantees that the next chunk is never shallower than the current node.
    let mut stack = [Open::default(); MAX_CODE_LEN];
    let (mut sp, mut nrec, mut rank, mut depth) = (0, 0, 0usize, 0u8);
    for c in &chunks[..nc] {
        while depth < c.depth {
            stack[sp] = Open {
                this: nrec,
                lrank: rank,
                depth,
                ..Open::default()
            };
            sp += 1;
            nrec += 1;
            depth += 1;
        }
        if c.bit == 0 {
            let s = items[usize::from(c.idx)]; // a leaf has no record
            r2s[rank] = s;
            if let Some(s2r) = s2r_opt.as_deref_mut() {
                s2r[usize::from(s)] = rank as u8;
            }
            rank += 1;
        } else {
            let op = if c.bit > 1 {
                KIND_FLAT | c.bit << 2
            } else {
                KIND_BOTH
            };
            sched[nrec] = Rec {
                op,
                param: rank as u8,
                right: 0,
            };
            nrec += 1;
            let syms = &items[usize::from(c.idx)..][..1 << c.bit];
            r2s[rank..rank + syms.len()].copy_from_slice(syms);
            if let Some(s2r) = s2r_opt.as_deref_mut() {
                for (i, &s) in syms.iter().enumerate() {
                    s2r[usize::from(s)] = (rank + i) as u8;
                }
            }
            rank += syms.len();
        }
        while sp > 0 {
            let f = &mut stack[sp - 1];
            if !f.right {
                (f.right, f.rrec, f.rrank) = (true, nrec, rank);
                depth = f.depth + 1;
                break;
            }
            // Only a left child can be a lone leaf: depth d's only singleton chunk is
            // length d's bit-0 chunk, which sorts first among depth-d chunks.
            let op = if f.rrec == f.this + 1 && f.rrank == f.lrank + 1 {
                KIND_LEAF_LEFT
            } else {
                KIND_FULL
            };
            sched[f.this] = Rec {
                op,
                param: (f.rrank - 1) as u8,
                right: (f.rrec - f.this) as u8,
            };
            sp -= 1;
        }
    }
    if s2r_opt.is_some() {
        r2s[rank..].fill(0);
    } else {
        r2s[rank..(rank + 64).min(R2S_LEN)].fill(0);
    }
    (*nranks, *nsched) = (rank as u16, nrec as u16);
    Ok(())
}
