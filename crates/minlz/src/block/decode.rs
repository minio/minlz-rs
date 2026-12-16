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

//! Safe MinLZ block decoder.
//!
//! Port of `decode.go:minLZDecodeGo`.  Two-loop structure: the fast loop
//! runs while `s + 16 <= src.len()` and uses raw-pointer loads/stores
//! behind that invariant; the tail loop bounds-checks every byte read.
//!
//! The fast loop copies short literals and short matches with one LZ4-style
//! 16-byte move, which writes past the end of the op.  It makes one only
//! where 16 bytes of output remain, so the decoder writes nothing past
//! `dlen` and needs no padding after it, the rule the SIMD block decoder
//! keeps with `SLACK`.  The room a move needs implies the bounds checks of
//! the op, so the move costs no more checks than an exact copy.
//!
//! Blocks of type 3 and 5 (`SPEC_DICT.md` 2.1, 2.5) run the same loops,
//! shaped by const generics, so type 0 blocks run the code they ran before.
//! The content is either in front of the output in the same buffer, or, when
//! relocating, in the dictionary: then only copies from before the block
//! take a slow path.  Type 5 blocks read entries of a phrase book in place.

use super::format::{MIN_COPY2_OFFSET, MIN_COPY3_OFFSET};
use crate::Error;
use crate::dict::PAD;
use core::ptr;

/// A phrase book as the decoder reads it (`SPEC_DICT.md` 1.4).
#[derive(Clone, Copy)]
pub(super) struct Book<'a> {
    /// The decoded phrase book.
    pub(super) buf: &'a [u8],
    /// Each entry number's offset in `buf` or'ed with its length << 24. [`PAD`] bytes are
    /// readable in `buf` at each offset, so an entry copies with one move of 64 bytes.
    pub(super) dir: &'a [u32; 65536],
}

/// Decode `src` into the buffer at `dst_ptr`.
///
/// On success the function writes exactly `dlen` valid bytes into
/// `dst_ptr[..dlen]`.  It writes nothing past `dst_ptr[..dlen]`, on
/// success or on error.
///
/// # Safety
/// - `dst_ptr` must point to at least `dlen` writable bytes within a
///   single allocation.
/// - The bytes in `dst_ptr[..dlen]` may be uninitialised on entry; on
///   `Ok(())` they are fully written.
#[inline(never)]
pub(super) unsafe fn minlz_decode(dst_ptr: *mut u8, dlen: usize, src: &[u8]) -> Result<(), Error> {
    page_align();
    // SAFETY: the caller's contract, without content and phrase book.
    unsafe { decode::<false, false>(dst_ptr, 0, dlen, src, 1, &[], None) }
}

/// Starts the code after it at a 64-byte boundary in the function's own 4 KiB page: an alignment
/// directive that pads at most 1 byte, so not at all, still aligns the function to a page, and a
/// jump skips the padding to the next 64 bytes. The code of an `#[inline(never)]` function under
/// 4 KiB that starts with it, such as [`minlz_decode`], then lies the same wherever the linker
/// puts it. Across a page, or at other offsets from 64 bytes, the decode loop of blocks of type 0
/// ran up to 10% slower on AMD Zen 5, at places that unrelated changes to the crate gave it. The
/// linker skips up to 4 KiB before the function.
///
/// Not on Apple targets: Mach-O has no section per function, so the directive would align the
/// code of the whole object, and the function would keep the page offset the code before it has.
#[inline(always)]
pub(super) fn page_align() {
    #[cfg(all(target_arch = "x86_64", not(target_vendor = "apple"), not(miri)))]
    // SAFETY: alignment directives, and a jump over their padding to the code after them.
    unsafe {
        core::arch::asm!(
            ".p2align 12, 0x90, 1",
            "jmp 2f",
            ".p2align 6, 0xcc",
            "2:",
            options(nomem, nostack, preserves_flags)
        );
    }
}

/// Decodes `src`, the body of a MinLZ block of type 3, or of type 5 with `book`, after the
/// content: `dst_ptr[..d0]` holds the content, and the output goes to `dst_ptr[d0..dlen]`. The
/// repeat offset starts at `offset`, and copies may reach back to `dst_ptr[0]`.
///
/// It writes nothing outside `dst_ptr[d0..dlen]`, on success or on error.
///
/// # Safety
/// - `d0 <= dlen`, and `dst_ptr[..dlen]` lies in one allocation, with `dst_ptr[..d0]`
///   initialised and `dst_ptr[d0..dlen]` writable (it may be uninitialised; on `Ok(())` it is
///   fully written).
/// - `offset >= 1`.
/// - [`PAD`] bytes of `book.buf` are readable at each offset of `book.dir`.
pub(super) unsafe fn minlz_decode_after(
    dst_ptr: *mut u8,
    d0: usize,
    dlen: usize,
    src: &[u8],
    offset: usize,
    book: Option<Book<'_>>,
) -> Result<(), Error> {
    // SAFETY: the caller's contract.
    unsafe {
        match book {
            None => decode_dict::<false, false>(dst_ptr, d0, dlen, src, offset, &[], None),
            Some(_) => decode_dict::<false, true>(dst_ptr, d0, dlen, src, offset, &[], book),
        }
    }
}

/// Decodes `src`, the body of a MinLZ block of type 3, or of type 5 with `book`, to
/// `dst_ptr[..dlen]` with the content in `cont`: the content followed by [`PAD`] more bytes. The
/// repeat offset starts at `offset`, and copies from before the block read `cont`.
///
/// It writes nothing outside `dst_ptr[..dlen]`, on success or on error.
///
/// # Safety
/// - `dst_ptr` points to `dlen` writable bytes within a single allocation, which `cont` and
///   `book` don't overlap. They may be uninitialised; on `Ok(())` they are fully written.
/// - `cont.len() >= PAD`, and `offset >= 1`.
/// - [`PAD`] bytes of `book.buf` are readable at each offset of `book.dir`.
pub(super) unsafe fn minlz_decode_reloc(
    dst_ptr: *mut u8,
    dlen: usize,
    src: &[u8],
    offset: usize,
    cont: &[u8],
    book: Option<Book<'_>>,
) -> Result<(), Error> {
    debug_assert!(cont.len() >= PAD);
    // SAFETY: the caller's contract.
    unsafe {
        match book {
            None => decode_dict::<true, false>(dst_ptr, 0, dlen, src, offset, cont, None),
            Some(_) => decode_dict::<true, true>(dst_ptr, 0, dlen, src, offset, cont, book),
        }
    }
}

/// Is [`decode`] in a function of its own for each layout and type, aligned as [`minlz_decode`]:
/// the blocks of types 3 and 5 sped up or slowed down by as much as those of type 0 with where
/// the linker put their decoders.
///
/// # Safety
/// The contract of [`decode`].
#[inline(never)]
unsafe fn decode_dict<const RELOC: bool, const BOOK: bool>(
    dst_ptr: *mut u8,
    d0: usize,
    dlen: usize,
    src: &[u8],
    offset: usize,
    cont: &[u8],
    book: Option<Book<'_>>,
) -> Result<(), Error> {
    page_align();
    // SAFETY: the caller's contract.
    unsafe { decode::<RELOC, BOOK>(dst_ptr, d0, dlen, src, offset, cont, book) }
}

/// Decodes `src` to `dst_ptr[d0..dlen]` from the repeat offset `offset`. Positions count from
/// `dst_ptr`, and copies that reach before position 0 are invalid.
///
/// With `RELOC`, a copy that reaches before the output reads the content, `cont` without its
/// last [`PAD`] bytes, as if it were in front of `dst_ptr`. With `BOOK`, repeat length values
/// 25-28 are entries of `book` (`SPEC_DICT.md` 2.5).
///
/// # Safety
/// - `d0 <= dlen`, and `dst_ptr[..dlen]` lies in one allocation, with `dst_ptr[..d0]`
///   initialised and `dst_ptr[d0..dlen]` writable.
/// - `offset >= 1`: the copy loops don't check the offset that a block starts with.
/// - With `RELOC`: `d0 == 0`, `cont.len() >= PAD`, and `cont` doesn't overlap the output.
/// - `book` is `Some` exactly with `BOOK`, with [`PAD`] bytes of `book.buf` readable at each
///   offset of `book.dir`, outside the output.
#[inline(always)]
unsafe fn decode<const RELOC: bool, const BOOK: bool>(
    dst_ptr: *mut u8,
    d0: usize,
    dlen: usize,
    src: &[u8],
    mut offset: usize,
    cont: &[u8],
    book: Option<Book<'_>>,
) -> Result<(), Error> {
    debug_assert!(offset >= 1);
    let src_len = src.len();
    let src_ptr = src.as_ptr();

    let mut d: usize = d0;
    let mut s: usize = 0;

    // -------- Fast loop ----------------------------------------------------
    // Invariant on entry to each iteration: `s + 16 <= src_len`.
    // The tighter `+ 16` (vs Go's `+ 11`) lets us do 16-byte overshoot
    // reads from `src` for the literal fast path.  The last ≤15 bytes of
    // `src` go through the tail loop.
    if src_len >= 16 {
        let fast_limit = src_len - 16;
        while s <= fast_limit {
            // SAFETY: invariant `s + 16 <= src_len` gives us 16 bytes.
            let tag = unsafe { *src_ptr.add(s) };
            let length;
            match tag & 0x03 {
                0 => {
                    // tagLiteral / tagRepeat
                    let v = tag;
                    let x = v >> 3;
                    length = if x < 29 {
                        s += 1;
                        x as usize + 1
                    } else if x == 29 {
                        let n = unsafe { *src_ptr.add(s + 1) } as usize;
                        s += 2;
                        30 + n
                    } else if x == 30 {
                        let n = unsafe { read_u16_le(src_ptr.add(s + 1)) } as usize;
                        s += 3;
                        30 + n
                    } else {
                        let n = unsafe { read_u32_le(src_ptr.add(s)) >> 8 } as usize;
                        s += 4;
                        30 + n
                    };
                    if v & 4 == 0 {
                        // Literal: copy, advance, and skip the docopy below.
                        // `s` is at most 4 past the iteration's start, so
                        // `src_len - s` does not wrap.
                        if length <= 16 && src_len - s >= 16 && dlen - d >= 16 {
                            // SAFETY: 16 bytes are readable at `s` and
                            // writable at `d`, and the literal's `length ≤
                            // 16` bytes lie inside both.
                            unsafe { copy16(src_ptr.add(s), dst_ptr.add(d)) };
                        } else {
                            if length > dlen - d || length > src_len - s {
                                return Err(Error::Corrupt("literal length out of bounds"));
                            }
                            // SAFETY: bounds checked above.
                            unsafe {
                                ptr::copy_nonoverlapping(src_ptr.add(s), dst_ptr.add(d), length)
                            };
                        }
                        d += length;
                        s += length;
                        continue;
                    }
                    if BOOK && x.wrapping_sub(25) < 4 {
                        // SAFETY: `BOOK` comes with a phrase book.
                        let book = unsafe { book.unwrap_unchecked() };
                        // SAFETY: `s` is 1 past the iteration's start, so 15
                        // bytes are readable at `s`.
                        let b = unsafe { read_u16_le(src_ptr.add(s)) } as usize;
                        let (e, lits) = match x {
                            25 => {
                                s += 1;
                                (b & 63, ((b >> 6) & 3) + 1)
                            }
                            26 => {
                                s += 1;
                                (b & 255, 0)
                            }
                            27 => {
                                s += 2;
                                (b & 0x3fff, (b >> 14) + 1)
                            }
                            _ => {
                                s += 2;
                                (b, 0)
                            }
                        };
                        if lits > dlen - d {
                            return Err(Error::Corrupt("literal length out of bounds"));
                        }
                        // `s` is at most 3 past the iteration's start, so 13
                        // bytes are readable at `s`.  The entry can be shorter
                        // than the 4 bytes moved, so they move only where
                        // they fit.
                        if dlen - d >= 4 {
                            // SAFETY: 4 bytes are readable at `s` and
                            // writable at `d`.
                            unsafe { ptr::copy_nonoverlapping(src_ptr.add(s), dst_ptr.add(d), 4) };
                        } else {
                            // SAFETY: `lits` bytes are readable at `s` and
                            // writable at `d`.
                            unsafe {
                                ptr::copy_nonoverlapping(src_ptr.add(s), dst_ptr.add(d), lits)
                            };
                        }
                        s += lits;
                        d += lits;
                        // SAFETY: `d <= dlen`; the caller's contract on `book`.
                        d = unsafe { copy_entry(dst_ptr, d, dlen, book, e as u16) }?;
                        continue;
                    }
                    // Repeat (bit 2 set): fall through to docopy with the
                    // length computed above and the previous `offset`.
                }
                1 => {
                    // tagCopy1
                    let lo16 = unsafe { read_u16_le(src_ptr.add(s)) };
                    let len_field = ((lo16 >> 2) & 15) as usize;
                    offset = ((lo16 >> 6) as usize) + 1;
                    if len_field == 15 {
                        length = unsafe { *src_ptr.add(s + 2) } as usize + 18;
                        s += 3;
                    } else {
                        length = len_field + 4;
                        s += 2;
                    }
                }
                2 => {
                    // tagCopy2
                    let raw = (tag >> 2) as usize;
                    offset = unsafe { read_u16_le(src_ptr.add(s + 1)) } as usize;
                    length = if raw <= 60 {
                        s += 3;
                        raw + 4
                    } else if raw == 61 {
                        let n = unsafe { *src_ptr.add(s + 3) } as usize;
                        s += 4;
                        n + 64
                    } else if raw == 62 {
                        let n = unsafe { read_u16_le(src_ptr.add(s + 3)) } as usize;
                        s += 5;
                        n + 64
                    } else {
                        // raw == 63
                        let n = unsafe { read_u32_le(src_ptr.add(s + 2)) >> 8 } as usize;
                        s += 6;
                        n + 64
                    };
                    offset += MIN_COPY2_OFFSET;
                }
                _ => {
                    // 0b11 — Copy2-fused or Copy3
                    let val = unsafe { read_u32_le(src_ptr.add(s)) };
                    let is_copy3 = val & 4 != 0;
                    let mut lit_len = ((val >> 3) & 3) as usize;
                    if !is_copy3 {
                        length = 4 + (((val >> 5) & 7) as usize);
                        offset = ((val >> 8) & 0xffff) as usize + MIN_COPY2_OFFSET;
                        s += 3;
                        lit_len += 1; // fused Copy2 has 1..=4 literals
                    } else {
                        let length_tmp = (val >> 5) & 63;
                        offset = (val >> 11) as usize + MIN_COPY3_OFFSET;
                        length = if length_tmp <= 60 {
                            s += 4;
                            length_tmp as usize + 4
                        } else if length_tmp == 61 {
                            let n = unsafe { *src_ptr.add(s + 4) } as usize;
                            s += 5;
                            n + 64
                        } else if length_tmp == 62 {
                            let n = unsafe { read_u16_le(src_ptr.add(s + 4)) } as usize;
                            s += 6;
                            n + 64
                        } else {
                            let n = unsafe { read_u32_le(src_ptr.add(s + 3)) >> 8 } as usize;
                            s += 7;
                            n + 64
                        };
                    }
                    if lit_len > 0 {
                        if dlen - d < 4 {
                            return Err(Error::Corrupt("truncated output tail"));
                        }
                        // Fast-path: write 4 bytes; unused trailing bytes
                        // will be overwritten by the next op.
                        unsafe { ptr::copy_nonoverlapping(src_ptr.add(s), dst_ptr.add(d), 4) };
                        s += lit_len;
                        d += lit_len;
                    }
                }
            }
            // docopy: emit `length` bytes from `dst[d-offset..]`.
            if length <= 16 && offset >= 16 && d >= offset && dlen - d >= 16 {
                // A short copy at an offset of 16 or more reads 16 bytes that
                // end at or before `d`, so it takes one 16-byte move.
                // SAFETY: `dst[d-offset..][..16]` is written and ends at or
                // before `d`, and 16 bytes are writable at `d`, which holds
                // the copy's `length ≤ 16` bytes.
                unsafe { copy16(dst_ptr.add(d - offset), dst_ptr.add(d)) };
            } else if d < offset || length > dlen - d {
                // SAFETY: `d < offset`; the caller's contract on `cont`.
                let ok = RELOC
                    && d < offset
                    && unsafe { copy_from_content(dst_ptr, d, dlen, offset, length, cont) };
                if !ok {
                    return Err(Error::Corrupt("match copy out of bounds"));
                }
            } else {
                // SAFETY: `d + length ≤ dlen`, `d ≥ offset`, both checked above.
                unsafe {
                    if offset > length {
                        // Disjoint ranges — pure memcpy.
                        ptr::copy_nonoverlapping(dst_ptr.add(d - offset), dst_ptr.add(d), length);
                    } else {
                        forward_copy_ptr(dst_ptr, d, offset, length);
                    }
                }
            }
            d += length;
        }
    }

    // -------- Tail loop ----------------------------------------------------
    // Bounds-checked path for the last ≤15 source bytes.  We *cannot* form
    // a long-lived `&mut [u8]` over the destination here: the docopy path
    // below writes through `dst_ptr` directly (raw pointer), which under
    // Stacked Borrows invalidates any concurrently-live `&mut [u8]` tag.
    // Mixing the two access kinds is real UB — miri catches it.  So we
    // stick with raw pointers in this loop too; only `src` is borrow-safe.
    while s < src_len {
        let tag = src[s];
        let length;
        match tag & 0x03 {
            0 => {
                let v = tag;
                let x = v >> 3;
                length = if x < 29 {
                    s += 1;
                    x as usize + 1
                } else if x == 29 {
                    s += 2;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    (src[s - 1] as usize) + 30
                } else if x == 30 {
                    s += 3;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    ((src[s - 2] as usize) | ((src[s - 1] as usize) << 8)) + 30
                } else {
                    s += 4;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    ((src[s - 3] as usize)
                        | ((src[s - 2] as usize) << 8)
                        | ((src[s - 1] as usize) << 16))
                        + 30
                };
                if v & 4 == 0 {
                    if length > dlen - d || length > src_len - s {
                        return Err(Error::Corrupt("literal length out of bounds"));
                    }
                    // SAFETY: bounds checked above; src and dst are
                    // disjoint allocations.
                    unsafe {
                        ptr::copy_nonoverlapping(src_ptr.add(s), dst_ptr.add(d), length);
                    }
                    d += length;
                    s += length;
                    continue;
                }
                if BOOK && x.wrapping_sub(25) < 4 {
                    // SAFETY: `BOOK` comes with a phrase book.
                    let book = unsafe { book.unwrap_unchecked() };
                    let n = if x <= 26 { 1 } else { 2 };
                    if src_len - s < n {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    let mut b = src[s] as usize;
                    if n == 2 {
                        b |= (src[s + 1] as usize) << 8;
                    }
                    s += n;
                    let (e, lits) = match x {
                        25 => (b & 63, (b >> 6) + 1),
                        27 => (b & 0x3fff, (b >> 14) + 1),
                        _ => (b, 0),
                    };
                    if lits > dlen - d || lits > src_len - s {
                        return Err(Error::Corrupt("literal length out of bounds"));
                    }
                    // SAFETY: bounds checked above; src and dst are disjoint.
                    unsafe { ptr::copy_nonoverlapping(src_ptr.add(s), dst_ptr.add(d), lits) };
                    d += lits;
                    s += lits;
                    // SAFETY: `d <= dlen`; the caller's contract on `book`.
                    d = unsafe { copy_entry(dst_ptr, d, dlen, book, e as u16) }?;
                    continue;
                }
                // Repeat: fall through to docopy.
            }
            1 => {
                s += 2;
                if s > src_len {
                    return Err(Error::Corrupt("truncated input"));
                }
                let lo16 = ((src[s - 2] as u16) | ((src[s - 1] as u16) << 8)) as u32;
                let len_field = ((src[s - 2] >> 2) & 15) as usize;
                offset = ((lo16 >> 6) as usize) + 1;
                if len_field == 15 {
                    s += 1;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    length = (src[s - 1] as usize) + 18;
                } else {
                    length = len_field + 4;
                }
            }
            2 => {
                s += 3;
                if s > src_len {
                    return Err(Error::Corrupt("truncated input"));
                }
                let raw = (src[s - 3] >> 2) as usize;
                offset = (src[s - 2] as usize) | ((src[s - 1] as usize) << 8);
                length = if raw <= 60 {
                    raw + 4
                } else if raw == 61 {
                    s += 1;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    (src[s - 1] as usize) + 64
                } else if raw == 62 {
                    s += 2;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    ((src[s - 2] as usize) | ((src[s - 1] as usize) << 8)) + 64
                } else {
                    s += 3;
                    if s > src_len {
                        return Err(Error::Corrupt("truncated input"));
                    }
                    ((src[s - 3] as usize)
                        | ((src[s - 2] as usize) << 8)
                        | ((src[s - 1] as usize) << 16))
                        + 64
                };
                offset += MIN_COPY2_OFFSET;
            }
            _ => {
                s += 4;
                if s > src_len {
                    return Err(Error::Corrupt("truncated input"));
                }
                let val = (src[s - 4] as u32)
                    | ((src[s - 3] as u32) << 8)
                    | ((src[s - 2] as u32) << 16)
                    | ((src[s - 1] as u32) << 24);
                let is_copy3 = val & 4 != 0;
                let mut lit_len = ((val >> 3) & 3) as usize;
                if !is_copy3 {
                    length = 4 + (((val >> 5) & 7) as usize);
                    offset = ((val >> 8) & 0xffff) as usize + MIN_COPY2_OFFSET;
                    s -= 1;
                    lit_len += 1;
                } else {
                    let length_tmp = (val >> 5) & 63;
                    offset = (val >> 11) as usize + MIN_COPY3_OFFSET;
                    length = if length_tmp <= 60 {
                        length_tmp as usize + 4
                    } else if length_tmp == 61 {
                        s += 1;
                        if s > src_len {
                            return Err(Error::Corrupt("truncated input"));
                        }
                        (src[s - 1] as usize) + 64
                    } else if length_tmp == 62 {
                        s += 2;
                        if s > src_len {
                            return Err(Error::Corrupt("truncated input"));
                        }
                        ((src[s - 2] as usize) | ((src[s - 1] as usize) << 8)) + 64
                    } else {
                        s += 3;
                        if s > src_len {
                            return Err(Error::Corrupt("truncated input"));
                        }
                        ((src[s - 3] as usize)
                            | ((src[s - 2] as usize) << 8)
                            | ((src[s - 1] as usize) << 16))
                            + 64
                    };
                }
                if lit_len > 0 {
                    if lit_len > dlen - d || s + lit_len > src_len {
                        return Err(Error::Corrupt("literal length out of bounds"));
                    }
                    // SAFETY: bounds checked above.
                    unsafe {
                        ptr::copy_nonoverlapping(src_ptr.add(s), dst_ptr.add(d), lit_len);
                    }
                    d += lit_len;
                    s += lit_len;
                }
            }
        }
        if offset == 0 || d < offset || length > dlen - d {
            // SAFETY: `d < offset`; the caller's contract on `cont`.
            let ok = RELOC
                && d < offset
                && unsafe { copy_from_content(dst_ptr, d, dlen, offset, length, cont) };
            if !ok {
                return Err(Error::Corrupt("match offset out of bounds"));
            }
        } else {
            // SAFETY: `d + length ≤ dlen`, `d ≥ offset`, both checked above.
            unsafe {
                if offset > length {
                    ptr::copy_nonoverlapping(dst_ptr.add(d - offset), dst_ptr.add(d), length);
                } else {
                    forward_copy_ptr(dst_ptr, d, offset, length);
                }
            }
        }
        d += length;
    }

    if d != dlen {
        return Err(Error::Corrupt("output length mismatch"));
    }
    Ok(())
}

/// Copies entry `e` of `book` to `dst_ptr[d..]`, and returns the position after it, or an error
/// if it doesn't end by `dlen`.
///
/// # Safety
/// `d <= dlen`, `dst_ptr[d..dlen]` is writable, and [`PAD`] bytes of `book.buf` are readable at
/// each offset of `book.dir`, outside the output.
#[inline(always)]
unsafe fn copy_entry(
    dst_ptr: *mut u8,
    d: usize,
    dlen: usize,
    book: Book<'_>,
    e: u16,
) -> Result<usize, Error> {
    let en = book.dir[e as usize] as usize;
    let (at, len) = (en & ((1 << 24) - 1), en >> 24);
    if len > dlen - d {
        return Err(Error::Corrupt("entry out of bounds"));
    }
    debug_assert!(at + PAD <= book.buf.len());
    // Entries are at most 64 bytes, PAD, so one 64-byte move copies any entry where it fits.
    // SAFETY: PAD bytes are readable at `at` (the caller's contract), and PAD or `len` bytes are
    // writable at `d`.
    unsafe {
        let p = book.buf.as_ptr().add(at);
        if dlen - d >= PAD {
            ptr::copy_nonoverlapping(p, dst_ptr.add(d), PAD);
        } else {
            ptr::copy_nonoverlapping(p, dst_ptr.add(d), len);
        }
    }
    Ok(d + len)
}

/// Copies `length` bytes from `offset` back to `dst_ptr[d..]`, for a copy that starts
/// `offset - d` bytes before the output, in the content of `cont`, and reports whether the copy
/// is valid. A copy that runs past the content continues at the start of the output, forwards
/// like any overlapping copy.
///
/// # Safety
/// `d < offset`, `d <= dlen`, `dst_ptr[..d]` is written and `dst_ptr[d..dlen]` writable, and
/// `cont` is the content followed by [`PAD`] bytes, outside the output.
#[inline]
unsafe fn copy_from_content(
    dst_ptr: *mut u8,
    d: usize,
    dlen: usize,
    offset: usize,
    length: usize,
    cont: &[u8],
) -> bool {
    let back = offset - d;
    let cl = cont.len() - PAD;
    if back > cl || length > dlen - d {
        return false;
    }
    // SAFETY: the copy starts `back <= cl` bytes before the end of the content, and PAD ≥ 16
    // bytes follow it, so 16 or `min(length, back)` bytes are readable there; as many are
    // writable at `d`, since `length <= dlen - d`. The rest of the copy writes
    // `dst_ptr[offset..d + length]` from `dst_ptr[0..]`, `offset` bytes behind: the bytes up to
    // `offset = d + back` are written before it, and an overlapping copy runs forwards.
    unsafe {
        let p = cont.as_ptr().add(cl - back);
        if length <= 16 && dlen - d >= 16 {
            // Past the content it moves padding, which the rest of the copy overwrites.
            copy16(p, dst_ptr.add(d));
        } else {
            ptr::copy_nonoverlapping(p, dst_ptr.add(d), length.min(back));
        }
        if length > back {
            // The rest copies from position 0 of the output to `d + back = offset`.
            let rest = length - back;
            if offset > rest {
                ptr::copy_nonoverlapping(dst_ptr, dst_ptr.add(offset), rest);
            } else {
                forward_copy_ptr(dst_ptr, offset, offset, rest);
            }
        }
    }
    true
}

/// Move 16 bytes from `src` to `dst` with one unaligned load and store.
///
/// # Safety
/// 16 bytes must be readable at `src` and writable at `dst`, and the two
/// ranges must not overlap.
#[inline(always)]
unsafe fn copy16(src: *const u8, dst: *mut u8) {
    // SAFETY: the caller's contract; unaligned accesses need no alignment.
    unsafe { ptr::write_unaligned(dst as *mut u128, ptr::read_unaligned(src as *const u128)) };
}

/// LZ77 forward copy: `dst[d+i] = dst[d-offset+i]` for `i ∈ [0, length)`.
///
/// Used when `offset <= length`, where the read range overlaps the write
/// range and earlier writes in the same copy may be read. As in Go's amd64
/// decoder, a copy of 128 bytes or more copies the decoded prefix, which
/// doubles each step, and a shorter one copies 16 bytes at a time while
/// `offset >= 16`.
///
/// # Safety
/// - `d >= offset`
/// - `d + length <= allocated length of `dst_ptr`'s buffer`
#[inline(always)]
unsafe fn forward_copy_ptr(dst_ptr: *mut u8, d: usize, offset: usize, length: usize) {
    debug_assert!(offset > 0);
    debug_assert!(offset <= length);
    // SAFETY: caller guarantees `d + length` is in-bounds and `d >= offset`. Every
    // copy reads only bytes before the ones it writes.
    unsafe {
        let src = dst_ptr.add(d - offset);
        let dst = dst_ptr.add(d);
        if length >= 128 {
            let mut done = 0;
            while done < length {
                let n = (offset + done).min(length - done);
                ptr::copy_nonoverlapping(src, dst.add(done), n);
                done += n;
            }
            return;
        }
        let mut i = 0;
        if offset >= 16 {
            while length - i >= 16 {
                ptr::copy_nonoverlapping(src.add(i), dst.add(i), 16);
                i += 16;
            }
        }
        while i < length {
            *dst.add(i) = *src.add(i);
            i += 1;
        }
    }
}

#[inline(always)]
unsafe fn read_u16_le(p: *const u8) -> u16 {
    // SAFETY: caller guarantees 2 bytes readable at `p`.
    unsafe { ptr::read_unaligned(p as *const u16).to_le() }
}

#[inline(always)]
unsafe fn read_u32_le(p: *const u8) -> u32 {
    // SAFETY: caller guarantees 4 bytes readable at `p`.
    unsafe { ptr::read_unaligned(p as *const u32).to_le() }
}

#[cfg(all(test, target_arch = "x86_64", not(target_vendor = "apple"), not(miri)))]
mod tests {
    use super::*;

    /// The decoders and SIMD loops that [`page_align`] aligns start a page.
    #[test]
    fn page_aligned() {
        let fns = [
            minlz_decode as *const (),
            decode_dict::<false, false> as *const (),
            decode_dict::<false, true> as *const (),
            decode_dict::<true, false> as *const (),
            decode_dict::<true, true> as *const (),
        ];
        for (i, f) in fns
            .into_iter()
            .chain(crate::block::simd::page_aligned())
            .enumerate()
        {
            assert!((f as usize).is_multiple_of(4096), "decoder {i} at {f:p}");
        }
    }
}
