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

//! SIMD blocks (block type 1), described in `SPEC_SIMD.md` of the Go repository.
//!
//! Port of the shared part of Go's `decode-simd.go`. Go's `simd` name prefix is dropped
//! inside this module: `simdMaxLen` is [`MAX_LEN`], `simdLayouts` is [`LAYOUTS`].

mod decode;
#[cfg(test)]
mod decode_tests;
mod exec;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod exec_avx2;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod exec_avx512;
#[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
mod exec_neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
mod exec_wasm;

pub(crate) use decode::{decode_simd, decode_simd_hash, set_table_cache_slots};
#[cfg(fuzzing)]
pub(crate) use exec::fuzz_tiers;

use super::format::get_uvarint;
use crate::Error;

mod encode;
mod parse_best;
mod parse_better;
mod parse_block;
mod parse_fast;
mod parse_ultra;

pub(crate) use encode::{MAX_LONG, encode_block_simd};

/// Decodes block, a SIMD block from its flags byte that decodes to size bytes, into dst from
/// start, keeping `dst[..start]`, which is all dst keeps on error.
///
/// The output must be initialized, as the fast loops load bytes past the output position (see
/// the [memory rules](exec)). Like Go's `Decode`, it decodes over the bytes dst holds after
/// start, and zero-fills only past them.
// Inlined, it made the classic decoder in block::decode_at 3-4% slower at 4 MB blocks.
#[inline(never)]
pub(crate) fn decode_at(
    dst: &mut Vec<u8>,
    start: usize,
    size: usize,
    block: &[u8],
) -> Result<(), Error> {
    if start == 0 && dst.capacity() < size {
        // Zeroed allocations of large blocks get fresh zero pages instead of a fill.
        *dst = vec![0; size];
    } else {
        dst.resize(start + size, 0);
    }
    decode_simd(&mut dst[start..], block).inspect_err(|_| dst.truncate(start))
}

pub(crate) const BLOCK_TYPE: u64 = 1;
pub(crate) const MIN_SAVING: usize = 64;
/// The most operations of a chunk: a chunk limit value of 6, capped to what a pivco block holds.
pub(crate) const MAX_CHUNK: usize = crate::pivco::MAX_BLOCK_SIZE;
/// The most chunks of a block.
pub(crate) const MAX_CHUNKS: usize = 128;
/// The most literal blocks of a block.
pub(crate) const MAX_LIT_BLOCKS: usize = 1024;
pub(crate) const MAX_LEN: usize = 32;
/// How far the fast loops write past the end of an operation: the AVX-512 loops for chunks with
/// many escapes copy 64 bytes at a time.
pub(crate) const SLACK: usize = 64;
/// The number of readable bytes after decoded streams and literals.
pub(crate) const PAD: usize = 64;
// The loops read literals up to SLACK bytes past their end, and only PAD keeps that readable.
const _: () = assert!(PAD >= SLACK);

// Streams, in chunk order, then the literals. DELTA is only a class layout, used by literals.
pub(crate) const TOK: usize = 0;
pub(crate) const LL: usize = 1;
pub(crate) const OFFC: usize = 2;
pub(crate) const ESC: usize = 3;
pub(crate) const LITS: usize = 4;
pub(crate) const DELTA: usize = 5;

// Entry modes.
pub(crate) const STORED: usize = 0;
pub(crate) const CURRENT: usize = 1;
pub(crate) const CODE_LENS: usize = 2;
pub(crate) const CLASS_LENS: usize = 3;
pub(crate) const DELTA_LENS: usize = 4;

/// The size of the code lengths table of each stream.
pub(crate) const CODE_BYTES: [usize; 5] = [68, 17, 88, 128, 128];

/// The base offset of each offset symbol, and the number of raw bits in the top byte.
/// Symbol 0 and symbols above 175 decode as offset 1.
pub(crate) static OFF_TAB: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut s = 0;
    while s < 256 {
        t[s] = if s == 0 || s > 175 {
            1
        } else if s < 16 {
            s as u32
        } else {
            let (b, m) = ((s + 16) >> 3, (s + 16) & 7);
            ((8 + m as u32) << (b - 3)) | ((b as u32 - 3) << 24)
        };
        s += 1;
    }
    t
};

/// A class layout. Values outside the stream's range have class 0xff.
pub(crate) struct Layout {
    pub(crate) class: [u8; 256],
    /// The in-class code length of each value.
    pub(crate) inlen: [u8; 256],
    /// Maximum allowed class code length `MAX_CODE_LEN - max(inlen[v] for v in class c)`.
    pub(crate) lim: [u8; 24],
    /// The number of classes.
    pub(crate) n: usize,
}

/// The class layouts, indexed by stream. For tokens, the classes are the match length code groups.
pub(crate) static LAYOUTS: [Layout; 6] = [
    new_layout(TOK, 0, 33),
    new_layout(LL, 1, 33),
    new_layout(OFFC, 1, 175),
    new_layout(ESC, 0, 255),
    new_layout(LITS, 0, 255),
    new_layout(DELTA, 0, 255),
];

const fn bits_len(x: usize) -> usize {
    (usize::BITS - x.leading_zeros()) as usize
}

/// Returns the class of a value, given the last value of each class.
const fn class_bounds(last: &[usize], v: usize) -> usize {
    let mut c = 0;
    while last[c] < v {
        c += 1;
    }
    c
}

const fn lit_class(b: u8) -> usize {
    if b == 0 {
        0
    } else if b == b'\t' || b == b'\n' || b == b'\r' {
        1
    } else if b < b' ' || b == 0x7f {
        2
    } else if b == b' ' {
        3
    } else if b.is_ascii_digit() {
        4
    } else if matches!(b, b'a' | b'e' | b'i' | b'n' | b'o' | b'r' | b's' | b't') {
        5
    } else if b.is_ascii_lowercase() {
        6
    } else if b.is_ascii_uppercase() {
        7
    } else if matches!(b, b'"' | b',' | b'-' | b'.' | b'/' | b':' | b'_') {
        8
    } else if b < 0x7f {
        9
    } else if b < 0xc0 {
        10
    } else if b >= 0xc2 && b <= 0xf4 {
        11
    } else {
        12
    }
}

const fn class_of(k: usize, v: usize) -> usize {
    match k {
        TOK => class_bounds(&[0, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 31, 32, 33], v),
        LL => class_bounds(&[1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 33], v),
        OFFC if v < 16 => bits_len(v) - 1,
        OFFC => (v + 16) >> 3,
        ESC => class_bounds(
            &[
                0, 1, 2, 4, 6, 10, 14, 22, 30, 46, 62, 94, 126, 190, 254, 255,
            ],
            v,
        ),
        LITS => lit_class(v as u8),
        _ if v == 128 => 8,
        _ => bits_len(if v < 256 - v { v } else { 256 - v }),
    }
}

/// Returns the layout of values lo to hi of stream k. Inside a class, values are in ascending
/// order and use a complete code of k or k+1 bits.
const fn new_layout(k: usize, lo: usize, hi: usize) -> Layout {
    let mut l = Layout {
        class: [0xff; 256],
        inlen: [0; 256],
        lim: [0; 24],
        n: 0,
    };
    let (mut cnt, mut idx) = ([0usize; 24], [0usize; 24]);
    let mut max_in = [0u8; 24];
    let mut v = lo;
    while v <= hi {
        let c = class_of(k, v);
        l.class[v] = c as u8;
        cnt[c] += 1;
        if c + 1 > l.n {
            l.n = c + 1;
        }
        v += 1;
    }
    v = lo;
    while v <= hi {
        let c = l.class[v] as usize;
        let k = bits_len(cnt[c]) - 1;
        l.inlen[v] = k as u8;
        if idx[c] >= (1 << (k + 1)) - cnt[c] {
            l.inlen[v] += 1;
        }
        if l.inlen[v] > max_in[c] {
            max_in[c] = l.inlen[v];
        }
        idx[c] += 1;
        v += 1;
    }
    let mut c = 0;
    while c < l.n {
        l.lim[c] = crate::pivco::MAX_CODE_LEN as u8 - max_in[c];
        c += 1;
    }
    l
}

/// Expands class code lengths `cl[..lay.n]` into symbol code lengths `lens[..256]` for the
/// first `syms` symbols (`syms <= 256`), setting unused and out-of-range symbols to 0.
pub(super) fn expand_class_lens(lay: &Layout, cl: &[u8; 32], syms: usize, lens: &mut [u8; 256]) {
    debug_assert!(syms <= 256 && lay.n <= 24);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::{
            i8x16_add, i8x16_eq, i8x16_splat, i8x16_sub, i8x16_swizzle, u8x16_splat, v128_andnot,
            v128_load, v128_or, v128_store,
        };
        // SAFETY: lay.class and lay.inlen have 256 bytes, and lay.class[syms..] is 0xff
        // (which i8x16_swizzle zeroes), so rounding syms up to a multiple of 16 stays <= 256.
        unsafe {
            let cl0 = v128_load(cl.as_ptr().cast());
            let zero = i8x16_splat(0);
            let cp = lay.class.as_ptr();
            let ip = lay.inlen.as_ptr();
            let lp = lens.as_mut_ptr();
            let end = (syms + 15) & !15;
            let mut v = 0usize;
            if lay.n <= 16 {
                while v < end {
                    let c = v128_load(cp.add(v).cast());
                    let x = i8x16_swizzle(cl0, c);
                    let inl = v128_load(ip.add(v).cast());
                    let out = v128_andnot(i8x16_add(x, inl), i8x16_eq(x, zero));
                    v128_store(lp.add(v).cast(), out);
                    v += 16;
                }
            } else {
                let cl1 = v128_load(cl.as_ptr().add(16).cast());
                let s16 = u8x16_splat(16);
                while v < end {
                    let c = v128_load(cp.add(v).cast());
                    let x = v128_or(i8x16_swizzle(cl0, c), i8x16_swizzle(cl1, i8x16_sub(c, s16)));
                    let inl = v128_load(ip.add(v).cast());
                    let out = v128_andnot(i8x16_add(x, inl), i8x16_eq(x, zero));
                    v128_store(lp.add(v).cast(), out);
                    v += 16;
                }
            }
            while v < 256 {
                v128_store(lp.add(v).cast(), zero);
                v += 16;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    {
        *lens = [0; 256];
        for (v, &c) in lay.class[..syms].iter().enumerate() {
            if c != 0xff {
                let x = cl[c as usize];
                lens[v] = (x + lay.inlen[v]) & ((x + 15) >> 4).wrapping_neg();
            }
        }
    }
}

/// Fast hash over `(mode, raw)` (valid serialized tables are 5..=128 bytes).
/// Callers mask with `(SLOTS - 1)` for their power-of-two cache size.
#[inline(always)]
pub(super) fn hash_table_key(mode: usize, raw: &[u8]) -> usize {
    let n = raw.len();
    let mut h = (mode as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    if n >= 8 {
        h ^= u64::from_le_bytes(raw[..8].try_into().unwrap());
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= u64::from_le_bytes(raw[n - 8..].try_into().unwrap());
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        if n > 16 {
            let mid = n >> 1;
            h ^= u64::from_le_bytes(raw[mid..mid + 8].try_into().unwrap());
            h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
    } else if n >= 4 {
        let a = u64::from(u32::from_le_bytes(raw[..4].try_into().unwrap()));
        let b = u64::from(u32::from_le_bytes(raw[n - 4..].try_into().unwrap()));
        h ^= a | (b << 32);
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    ((h ^ (h >> 32)) >> 24) as usize
}

/// Fast equality check for serialized table headers (`4..=128` bytes), avoiding `memcmp` calls
/// on the hot cache-hit path. Short headers (`n <= 16`) stay inline; longer `CODE_LENS` headers
/// call out-of-line SIMD128 compare on wasm32.
#[inline(always)]
pub(super) fn raw_table_eq(a: &[u8; 128], b: &[u8]) -> bool {
    let n = b.len();
    debug_assert!((4..=128).contains(&n));
    if n <= 16 {
        if n >= 8 {
            a[..8] == b[..8] && a[n - 8..n] == b[n - 8..n]
        } else {
            a[..4] == b[..4] && a[n - 4..n] == b[n - 4..n]
        }
    } else {
        raw_table_eq_long(a, b)
    }
}

#[inline(never)]
fn raw_table_eq_long(a: &[u8; 128], b: &[u8]) -> bool {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::{i8x16_bitmask, i8x16_eq, v128_load};
        let n = b.len();
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        // SAFETY: `16 < n <= 128 == a.len()` and `b.len() == n`.
        unsafe {
            let mut i = 0;
            while i + 16 <= n {
                let x = v128_load(ap.add(i).cast());
                let y = v128_load(bp.add(i).cast());
                if i8x16_bitmask(i8x16_eq(x, y)) != 0xFFFF {
                    return false;
                }
                i += 16;
            }
            if i < n {
                let x = v128_load(ap.add(n - 16).cast());
                let y = v128_load(bp.add(n - 16).cast());
                if i8x16_bitmask(i8x16_eq(x, y)) != 0xFFFF {
                    return false;
                }
            }
        }
        true
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    {
        a[..b.len()] == *b
    }
}

/// Reads the reverse varint that ends at the end of `b`.
/// Returns the value and its size, or None if it is invalid.
#[inline]
pub(crate) fn rvarint(b: &[u8]) -> Option<(u64, usize)> {
    const MAX_VARINT_LEN64: usize = 10;
    let (mut x, mut s) = (0u64, 0u32);
    for i in 0..b.len().min(MAX_VARINT_LEN64) {
        let c = b[b.len() - 1 - i];
        if c < 0x80 {
            if i == MAX_VARINT_LEN64 - 1 && c > 1 {
                return None;
            }
            return Some((x | (c as u64) << s, i + 1));
        }
        x |= ((c & 0x7f) as u64) << s;
        s += 7;
    }
    None
}

/// Parses the header of a SIMD block without its indicator byte.
/// Returns the decoded size and the block from its flags byte.
pub(crate) fn simd_header(src: &[u8]) -> Result<(usize, &[u8]), Error> {
    let (v, n) = match get_uvarint(src) {
        Some((v, n)) if n < src.len() && v <= u32::MAX as u64 => (v, n),
        _ => return Err(Error::Corrupt("bad SIMD block header")),
    };
    if v >> 24 != BLOCK_TYPE {
        return Err(Error::Unsupported);
    }
    let size = (v & ((1 << 24) - 1)) as usize;
    if size > super::MAX_BLOCK_SIZE {
        return Err(Error::TooLarge);
    }
    let f = src[n];
    if src.len() + MIN_SAVING > size || f & 0xe0 != 0 || f & 7 > 6 {
        return Err(Error::Corrupt("bad SIMD block flags or size"));
    }
    Ok((size, &src[n..]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Level, append_decoded, decode, encode};

    #[test]
    fn layout_sizes() {
        // Class counts behind SPEC_SIMD.md 4.2's class table sizes: 14 token groups (+4+4 flags), 11, 24, 16, 13, 9.
        let n: Vec<usize> = LAYOUTS.iter().map(|l| l.n).collect();
        assert_eq!(n, [14, 11, 24, 16, 13, 9]);
        assert_eq!(OFF_TAB[16], 16 | 1 << 24);
        assert_eq!(OFF_TAB[24], 32 | 2 << 24);
        assert_eq!(OFF_TAB[175] & 0xffffff, 15_728_640);
    }

    #[test]
    fn rvarint_spec_examples() {
        assert_eq!(rvarint(&[0x05]), Some((5, 1)));
        assert_eq!(rvarint(&[0x02, 0xac]), Some((300, 2)));
        assert_eq!(rvarint(&[0x06, 0x8d, 0xa0]), Some((100000, 3)));
        assert_eq!(rvarint(&[0x80]), None);
    }

    struct Case {
        src: Vec<u8>,
        block: Vec<u8>,
        /// block with a byte cut out.
        bad: Vec<u8>,
    }

    /// Inputs of short repeats, overlapping matches and delta-friendly counters, over and under
    /// 64 KiB, with their SIMD block at every SIMD level. Miri: one level, 3000 bytes.
    fn blocks() -> &'static [Case] {
        static B: std::sync::OnceLock<Vec<Case>> = std::sync::OnceLock::new();
        B.get_or_init(|| {
            let (sizes, levels): (&[usize], &[Level]) = if cfg!(miri) {
                (&[3000], &[Level::FastestSimd])
            } else {
                (
                    &[200_000, 30_000],
                    &[
                        Level::SuperFastSimd,
                        Level::FastestSimd,
                        Level::BalancedSimd,
                        Level::SmallestSimd,
                        Level::SuperFastSimdDelta,
                        Level::FastestSimdDelta,
                        Level::BalancedSimdDelta,
                    ],
                )
            };
            let mut src = Vec::new();
            let mut x = 1u32;
            while src.len() < sizes[0] {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let n = (x >> 24) as usize % 48 + 1;
                match x % 4 {
                    0 if src.len() > 64 => {
                        let o = (x >> 8) as usize % 40 + 1;
                        (0..n).for_each(|_| src.push(src[src.len() - o]));
                    }
                    1 => src.extend((0..n as u32).flat_map(|i| (i * 7 + x).to_le_bytes())),
                    _ => src.extend((0..n).map(|i| b"etaoin shrdlu"[(i + n) % 13])),
                }
            }
            let mut out = Vec::new();
            for &level in levels {
                for &n in sizes {
                    let mut block = Vec::new();
                    encode(&mut block, &src[..n], level).unwrap();
                    let typ = get_uvarint(&block[1..]).unwrap().0 >> 24;
                    assert_eq!(typ, BLOCK_TYPE, "{level:?}: not a SIMD block");
                    let mut bad = block.clone();
                    bad.remove(bad.len() / 2);
                    out.push(Case {
                        src: src[..n].to_vec(),
                        block,
                        bad,
                    });
                }
            }
            out
        })
    }

    /// decode decodes over the bytes dst holds, on every tier, without reallocating a dst with
    /// room for the output, and leaves dst empty on error.
    #[test]
    fn decode_reuses_dst() {
        for Case { src, block, bad } in blocks() {
            let n = src.len();
            exec::simd_tiers(|tier, pv| {
                for (len, cap) in [
                    (0, 0),
                    (n + 100, n + 100),
                    (n - 100, n),
                    (n / 3, n),
                    (10, 10),
                ] {
                    let what = format!("{n} bytes, {tier:?}, pivco {pv:?}, len {len} cap {cap}");
                    let fresh = || {
                        let mut v = Vec::with_capacity(cap);
                        v.resize(len, 0x5a);
                        v
                    };
                    let mut dst = fresh();
                    let (p, room) = (dst.as_ptr(), dst.capacity() >= n);
                    decode(&mut dst, block).unwrap();
                    assert!(dst == *src, "{what}");
                    assert!(!room || dst.as_ptr() == p, "{what}: reallocated");
                    let mut dst = fresh();
                    assert!(decode(&mut dst, bad).is_err(), "{what}");
                    assert!(dst.is_empty(), "{what}: error");
                    let mut dst = fresh();
                    assert!(decode(&mut dst, &block[..2]).is_err(), "{what}");
                    assert!(dst.is_empty(), "{what}: header error");
                }
            });
        }
    }

    /// append_decoded keeps the bytes dst holds, on every tier, without reallocating a dst with
    /// room for the output, and leaves dst as it was on error.
    #[test]
    fn append_decoded_keeps_prefix() {
        for Case { src, block, bad } in blocks() {
            exec::simd_tiers(|tier, pv| {
                for cap in [6, 6 + src.len()] {
                    let what = format!("{} bytes, {tier:?}, pivco {pv:?}, cap {cap}", src.len());
                    let fresh = || {
                        let mut v = Vec::with_capacity(cap);
                        v.extend_from_slice(b"prefix");
                        v
                    };
                    let mut dst = fresh();
                    let (p, room) = (dst.as_ptr(), dst.capacity() >= 6 + src.len());
                    append_decoded(&mut dst, block).unwrap();
                    assert!(dst[..6] == *b"prefix" && dst[6..] == *src, "{what}");
                    assert!(!room || dst.as_ptr() == p, "{what}: reallocated");
                    let mut dst = fresh();
                    assert!(append_decoded(&mut dst, bad).is_err(), "{what}");
                    assert_eq!(dst, b"prefix", "{what}");
                }
            });
        }
    }

    /// Appends into one Vec grow it geometrically, as Vec::reserve does.
    #[test]
    fn append_decoded_grows_geometrically() {
        let Case { src, block, .. } = blocks().last().unwrap();
        let n = if cfg!(miri) { 8 } else { 64 };
        exec::simd_tiers(|tier, pv| {
            let mut dst = Vec::new();
            let mut caps: Vec<usize> = Vec::new();
            for _ in 0..n {
                append_decoded(&mut dst, block).unwrap();
                if caps.last() != Some(&dst.capacity()) {
                    caps.push(dst.capacity());
                }
            }
            let what = format!("{tier:?}, pivco {pv:?}");
            assert!(dst.chunks(src.len()).all(|c| c == src), "{what}");
            assert_eq!(dst.len(), n * src.len(), "{what}");
            assert!(
                caps.windows(2).all(|w| w[1] >= w[0] * 3 / 2),
                "{what}: capacities {caps:?}"
            );
        });
    }
}
