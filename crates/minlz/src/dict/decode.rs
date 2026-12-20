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

//! Where blocks that use a dictionary decode: [`Dict::decode`] and [`DictDecoder`].
//!
//! A block decodes *in place*, into the caller's buffer, where copies that reach before the
//! output read the content in the dictionary, or *after the content*, in a buffer that holds the
//! content in front of the output (`SPEC_DICT.md` Appendix B). After the content, copies don't
//! test which side of the content they read, so blocks decode faster, but the content has to be
//! in front of them and the output has to be copied out, unless the caller reads it there, as
//! [`DictDecoder`] lets it.

use std::cell::Cell;

use super::{
    Dict, DictBlock, DictTag, MINLZ_DICT_BLOCK_TYPE, SIMD_DICT_BLOCK_TYPE, SIMD_PHRASE_BLOCK_TYPE,
};
use crate::Error;
use crate::block::{self, simd};

/// A content followed by room for the output of a block, `[content | room]`. Decoders never
/// write the content. The length of `buf` only grows, so the bytes after an output stay, and SIMD
/// blocks, whose output must be initialized, zero-fill only past the largest output so far.
#[derive(Clone, Default)]
struct Room {
    buf: Vec<u8>,
}

impl Room {
    /// Puts c in front of the room.
    fn load(&mut self, c: &[u8]) {
        let n = c.len().min(self.buf.len());
        self.buf[..n].copy_from_slice(&c[..n]);
        self.buf.extend_from_slice(&c[n..]);
    }

    /// Decodes src, whose header is blk if it uses d, after the content of d, which the room must
    /// hold, and returns the output. A block that fails leaves the room no larger: a header of a
    /// few bytes can claim nearly 8 MiB, which the thread or the decoder would keep committed.
    fn decode(&mut self, d: &Dict, src: &[u8], blk: Option<&DictBlock>) -> Result<&[u8], Error> {
        let (cl, len, cap) = (d.content_size(), self.buf.len(), self.buf.capacity());
        match self.decode_len(d, src, blk) {
            Ok(n) => Ok(&self.buf[cl..cl + n]),
            Err(e) => {
                if self.buf.capacity() > cap {
                    self.buf = self.buf[..len].to_vec();
                }
                Err(e)
            }
        }
    }

    /// Is [`decode`](Self::decode), which returns the size of the output.
    fn decode_len(
        &mut self,
        d: &Dict,
        src: &[u8],
        blk: Option<&DictBlock>,
    ) -> Result<usize, Error> {
        let cl = d.content_size();
        Ok(match blk {
            None => block::decode_into(&mut self.buf, cl, src)?,
            Some(b) if b.typ == SIMD_DICT_BLOCK_TYPE || b.typ == SIMD_PHRASE_BLOCK_TYPE => {
                let (size, typ, block) = simd::simd_header_of(b.header, true)?;
                if self.buf.len() < cl + size {
                    self.buf.resize(cl + size, 0);
                }
                let phrases = typ == SIMD_PHRASE_BLOCK_TYPE;
                simd::decode_simd_dict(
                    &mut self.buf[..cl + size],
                    block,
                    d,
                    phrases,
                    false,
                    false,
                )?;
                size
            }
            Some(b) => {
                block::decode_dict_into(&mut self.buf, cl, d, b)?;
                b.size
            }
        })
    }
}

/// The buffer of a thread that [`Dict::decode`] decodes blocks into after the content, from which
/// it copies their output.
#[derive(Default)]
struct Scratch {
    room: Room,
    /// The dictionary whose content the room holds.
    dict: Option<DictTag>,
    /// The dictionary of the last block if it decoded in place, and the sizes of the blocks of it
    /// in a row.
    last: Option<DictTag>,
    run: usize,
}

thread_local! {
    static SCRATCH: Cell<Scratch> = const {
        Cell::new(Scratch {
            room: Room { buf: Vec::new() },
            dict: None,
            last: None,
            run: 0,
        })
    };
}

#[cfg(any(test, fuzzing))]
thread_local! {
    /// Makes [`Dict::decode`] decode blocks of types 2 to 5 in place (true) or after the content
    /// (false), as Go's `dictDecodePlace` does for tests.
    pub(crate) static FORCE_PLACE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// The size, in sixteenths of the content size, from which a block of a dictionary whose content
/// the scratch buffer doesn't hold loads it, or None if blocks always decode in place: for blocks
/// of type 3; of type 5, which always decode in place; and of types 2 and 4 by
/// [`in_place_class`](simd::in_place_class): with AVX-512, with AVX2 or NEON, with the Go loops,
/// with wasm.
///
/// From timing (`examples/dict_decode.rs`, Zen 5; NEON not timed, taken to be as AVX2): with the
/// content there, blocks of 1 KiB to 1 MiB of type 3 decode 0-15% faster after it, the copy of
/// the output included; of types 2 and 4 with AVX-512 10-45%, of type 2 with AVX2 0-25% and with
/// the Go loops 15-60%. Blocks of type 4 with AVX2 and of type 5 gain nothing up to 32 KiB and
/// lose up to 10% from 64 KiB on, as entries replace most copies from the content; with the Go
/// loops type 4 gains up to 5%. Loading another content pays off from about these sizes, on one
/// thread and on eight. With wasm (wasmtime, one thread), blocks of type 2 gain 2-24% and of
/// type 4 0-2%, but the content copies at native speed: loading another pays off for blocks of
/// type 2 from a quarter of a content of 64 KiB, of 16 KiB sooner, and of type 4 only from
/// 256 KiB, by 1-2%.
const LOAD_T3: Option<usize> = Some(4);
const LOAD_SIMD: [[Option<usize>; 2]; 4] = [
    [Some(4), Some(8)],
    [Some(8), None],
    [Some(0), Some(16)],
    [Some(4), None],
];

/// The entry of [`LOAD_T3`] or [`LOAD_SIMD`] of blocks of type typ.
fn load_from(typ: u8) -> Option<usize> {
    match typ {
        MINLZ_DICT_BLOCK_TYPE => LOAD_T3,
        SIMD_DICT_BLOCK_TYPE => LOAD_SIMD[simd::in_place_class()][0],
        SIMD_PHRASE_BLOCK_TYPE => LOAD_SIMD[simd::in_place_class()][1],
        _ => None,
    }
}

impl Scratch {
    /// Reports whether a block of type typ and size bytes of d decodes after the content, and then
    /// puts the content of d in the room if it isn't there.
    ///
    /// After the content is mostly faster, even with the copy of the output, so blocks of the
    /// types that gain from it (see [`LOAD_SIMD`]) decode there when the room holds their
    /// content. Loading another content costs a copy of it, so blocks that are small next to it
    /// decode in place, unless the room is empty, or a run of blocks of the dictionary in a row
    /// adds up to the size of a block that loads: then the thread seems to have moved on to it.
    /// Without content both are the same, and in place saves the copy.
    fn after(&mut self, d: &Dict, size: usize, typ: u8) -> bool {
        let cl = d.content_size();
        #[cfg(any(test, fuzzing))]
        if let Some(p) = FORCE_PLACE.get() {
            return !p && self.load(d);
        }
        let Some(load) = load_from(typ).filter(|_| cl > 0) else {
            return false;
        };
        if self.dict.is_some_and(|t| d.is(&t)) {
            self.last = None;
            return true;
        }
        let mut run = size;
        if self.last.is_some_and(|t| d.is(&t)) {
            run = run.saturating_add(self.run);
        }
        if self.dict.is_some() && run.saturating_mul(16) < cl * load {
            (self.last, self.run) = (Some(d.tag()), run);
            return false;
        }
        self.last = None;
        self.load(d)
    }

    /// Puts the content of d in the room if it holds another, and returns true.
    fn load(&mut self, d: &Dict) -> bool {
        if !self.dict.is_some_and(|t| d.is(&t)) {
            self.room.load(d.content().bytes());
            self.dict = Some(d.tag());
        }
        true
    }
}

/// Decodes blk, a block of type 2 to 5 of d, into dst from start, keeping `dst[..start]`, all dst
/// keeps on error (Go `(*Dict).decodeMinLZ` and `(*Dict).decodeSIMD`): in place, or after the
/// content in the scratch buffer of the thread, then copied (see [`Scratch::after`]).
pub(super) fn decode_at(
    dst: &mut Vec<u8>,
    start: usize,
    d: &Dict,
    blk: &DictBlock,
) -> Result<(), Error> {
    let simd = blk.typ == SIMD_DICT_BLOCK_TYPE || blk.typ == SIMD_PHRASE_BLOCK_TYPE;
    let mut s = SCRATCH.try_with(Cell::take).unwrap_or_default();
    let res = if s.after(d, blk.size, blk.typ) {
        s.room.decode(d, &[], Some(blk)).map(|out| {
            dst.truncate(start);
            dst.extend_from_slice(out);
        })
    } else if simd {
        simd::decode_dict_at(dst, start, d, blk)
    } else {
        block::decode_dict_at(dst, start, d, blk)
    };
    let _ = SCRATCH.try_with(|c| c.set(s));
    res.inspect_err(|_| dst.truncate(start))
}

/// Decodes blocks that may use a dictionary into a buffer of its own, which holds the content
/// in front of the output, and lends out the output instead of copying it. Made by
/// [`Dict::decoder`].
///
/// [`Dict::decode`] decodes blocks into the caller's `Vec`: after the content in a buffer of the
/// thread, which all dictionaries share, then copies the output; or in place, which is slower
/// for most blocks, when the buffer holds another dictionary's content. A `DictDecoder` always
/// decodes after the content, never copies the output, and holds no locks. Its buffer is its own,
/// but SIMD blocks, as with [`decode`](crate::decode), use the thread's SIMD decoder, which keeps
/// a buffer the size of the largest block. It suits a thread or task that decodes many blocks of
/// one dictionary and reads each output before it decodes the next: then it takes 2-10% less time
/// than [`Dict::decode`], up to 20% less for SIMD blocks of 1 MiB (Zen 5). It copies the content
/// once, when it is made, and keeps the content and room for the largest block it has decoded
/// until it is dropped: make one per thread or task, not per block. A thread that uses many
/// dictionaries in turn is better served by [`Dict::decode`]: a decoder for each of 64
/// dictionaries made decoding 10-50% slower, as their buffers crowd the caches.
///
/// Blocks without a dictionary (types 0 and 1) decode too, after the content as well.
///
/// ```
/// use minlz::{Dict, Level};
///
/// let d = Dict::from_content(b"the records start with {\"id\":", None)?;
/// let mut blocks = Vec::new();
/// for i in 0..3 {
///     let mut b = Vec::new();
///     d.encode(&mut b, format!("{{\"id\":{i}}}").as_bytes(), Level::Balanced, None)?;
///     blocks.push(b);
/// }
/// let mut dec = d.decoder();
/// for (i, b) in blocks.iter().enumerate() {
///     let out: &[u8] = dec.decode(b)?;
///     assert_eq!(out, format!("{{\"id\":{i}}}").as_bytes());
/// }
/// # Ok::<(), minlz::Error>(())
/// ```
#[derive(Clone)]
pub struct DictDecoder {
    dict: Dict,
    room: Room,
}

impl std::fmt::Debug for DictDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DictDecoder")
            .field("dict", &self.dict)
            .finish_non_exhaustive()
    }
}

impl DictDecoder {
    pub(super) fn new(d: &Dict) -> DictDecoder {
        let mut room = Room::default();
        room.load(d.content().bytes());
        DictDecoder {
            dict: d.clone(),
            room,
        }
    }

    /// Decodes the block `src`, which may use the dictionary, and returns its output, which stays
    /// valid until the next call. Blocks of type 0 and 1 decode as with [`decode`](crate::decode).
    ///
    /// # Errors
    /// As [`Dict::decode`].
    pub fn decode(&mut self, src: &[u8]) -> Result<&[u8], Error> {
        let blk = self.dict.block_header(src)?;
        self.room.decode(&self.dict, src, blk.as_ref())
    }

    /// Returns the dictionary.
    pub fn dict(&self) -> &Dict {
        &self.dict
    }
}

/// Decodes src with d every way [`Dict::decode`] and [`DictDecoder`] can: as `Dict::decode`
/// chooses, forced in place and after the content, each appended to other bytes, and with a new
/// decoder whose room holds stale bytes, twice. All must agree, keep the other bytes on error,
/// and the result is their output or error. Miri takes each code path once: forced in place and
/// after the content, and the decoder once.
#[cfg(test)]
pub(crate) fn decode_ways(d: &Dict, src: &[u8]) -> Result<Vec<u8>, Error> {
    let mut res = Vec::new();
    let places: &[_] = if cfg!(miri) {
        &[Some(true), Some(false)]
    } else {
        &[None, Some(true), Some(false)]
    };
    for &place in places {
        FORCE_PLACE.set(place);
        let mut out = b"prefix".to_vec();
        let r = d.append_decoded(&mut out, src);
        FORCE_PLACE.set(None);
        assert!(
            out.starts_with(b"prefix"),
            "place {place:?}: prefix changed"
        );
        assert!(
            r.is_ok() || out.len() == 6,
            "place {place:?}: dst grew on error"
        );
        res.push(r.map(|()| out[6..].to_vec()));
    }
    let mut dec = d.decoder();
    let cl = d.content_size();
    dec.room.buf.resize(cl + 300, 0xa5);
    res.push(dec.decode(src).map(<[u8]>::to_vec));
    assert!(
        dec.room.buf[..cl] == *d.content().bytes(),
        "content changed"
    );
    if !cfg!(miri) {
        res.push(dec.decode(src).map(<[u8]>::to_vec));
    }
    for (i, r) in res.iter().enumerate() {
        assert_eq!(*r, res[0], "way {i}");
    }
    res.swap_remove(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Level;

    fn scratch<R>(f: impl FnOnce(&mut Scratch) -> R) -> R {
        let mut s = SCRATCH.take();
        let r = f(&mut s);
        SCRATCH.set(s);
        r
    }

    fn content(seed: u8, n: usize) -> Vec<u8> {
        let words = [
            &b"alpha "[..],
            b"beta ",
            b"gamma ",
            b"delta ",
            b"{\"k\":",
            b"},\n",
        ];
        let mut x = seed as usize;
        let mut c = Vec::new();
        while c.len() < n {
            x = x.wrapping_mul(1103515245).wrapping_add(12345);
            c.extend_from_slice(words[(x >> 16) % words.len()]);
        }
        c.truncate(n);
        c
    }

    /// Blocks of two dictionaries of every type, in turn and in runs, of sizes on both sides of
    /// the thresholds, decode alike every way, and the scratch buffer never shrinks.
    #[test]
    #[cfg_attr(miri, ignore = "slow")]
    fn decode_rule() {
        let ca = content(1, 16 << 10);
        let cb = content(2, 8 << 10);
        let entries: &[&[u8]] = &[b"alpha beta ", b"gamma delta {\"k\":"];
        let ds = [
            Dict::with_phrases(&ca, Some(5), entries),
            Dict::with_phrases(&cb, None, entries),
            Dict::from_content(&[], None).unwrap(),
        ];
        let levels = [
            Level::Fastest,
            Level::Balanced,
            Level::BalancedSimd,
            Level::Smallest,
            Level::SmallestSimd,
        ];
        let mut blocks = Vec::new();
        for (i, n) in [100, 900, 2000, 5000, 40000, 100].into_iter().enumerate() {
            let src = content(10 + i as u8, n);
            for (k, d) in ds.iter().enumerate() {
                for &l in &levels {
                    let mut b = Vec::new();
                    d.encode(&mut b, &src, l, None).unwrap();
                    blocks.push((k, b, src.clone()));
                }
            }
        }
        let mut types = [0; 6];
        let mut most = 0;
        let mut order: Vec<usize> = (0..blocks.len()).collect();
        // In turn, then in runs of the same dictionary.
        order.extend((0..blocks.len()).filter(|&i| blocks[i].0 == 0));
        order.extend((0..blocks.len()).filter(|&i| blocks[i].0 == 1));
        for i in order {
            let (k, b, src) = &blocks[i];
            let d = &ds[*k];
            let mut out = Vec::new();
            d.decode(&mut out, b).unwrap();
            assert!(out == *src, "block {i}");
            assert!(decode_ways(d, b).unwrap() == *src, "block {i}");
            let len = scratch(|s| s.room.buf.len());
            assert!(len >= most, "the scratch buffer shrank");
            most = len;
            if let Ok(Some(h)) = d.block_header(b) {
                types[h.typ as usize] += 1;
            }
        }
        assert!(types[2..].iter().all(|&n| n > 0), "block types {types:?}");
    }

    /// A decoder decodes blocks without a dictionary, of every kind, after the content, over the
    /// output of larger blocks and into new room, and keeps the content.
    #[test]
    fn decoder_plain_blocks() {
        let c = content(6, 300);
        let d = Dict::from_content(&c, None).unwrap();
        let mut dec = d.decoder();
        let src = content(7, 3000);
        let mut blocks = Vec::new();
        for (n, level) in [
            (3000, Level::Fastest),
            (200, Level::BalancedSimd),
            (2000, Level::Fastest),
        ] {
            let mut b = Vec::new();
            crate::encode(&mut b, &src[..n], level).unwrap();
            blocks.push((b, n));
        }
        let mut stored = Vec::new();
        block::encode_uncompressed(&mut stored, &src[..50]);
        blocks.push((stored, 50));
        blocks.push((vec![0], 0));
        let typ = |b: &[u8]| crate::block::format::get_uvarint(&b[1..]).unwrap().0 >> 24;
        assert!(typ(&blocks[0].0) == 0 && typ(&blocks[1].0) == 1);
        for (b, n) in blocks.iter().chain(blocks.iter().rev()) {
            assert!(dec.decode(b).unwrap() == &src[..*n]);
            assert!(dec.room.buf[..c.len()] == c);
        }
        assert!(dec.decode(&blocks[0].0[..20]).is_err());
        assert!(dec.decode(&blocks[1].0).unwrap() == &src[..200]);
    }

    /// A block without a dictionary decodes after the content as it does alone: its copies
    /// don't reach the content in front of it.
    #[test]
    fn decoder_plain_reach() {
        let d = Dict::from_content(b"0123456789abcdef", None).unwrap();
        let mut dec = d.decoder();
        // A literal "x", then a copy of 4 bytes from offset 1, or from offset 3, before the output.
        let near = [0x00, 0x05, 0x00, b'x', 0x01, 0x00];
        let far = [0x00, 0x05, 0x00, b'x', 0x81, 0x00];
        assert!(dec.decode(&near).unwrap() == b"xxxxx");
        assert!(dec.decode(&far).is_err());
        let mut out = Vec::new();
        assert!(d.decode(&mut out, &near).is_ok() && out == b"xxxxx");
        assert!(d.decode(&mut out, &far).is_err() && crate::decode(&mut out, &far).is_err());
    }

    /// A failed block whose header of a few bytes claims nearly the largest size leaves no room
    /// of that size in the scratch buffer or a decoder.
    #[test]
    fn failed_block_frees_room() {
        let cl = 1 << 10;
        let size = if cfg!(miri) {
            64 << 10
        } else {
            block::MAX_BLOCK_SIZE - cl
        };
        let d = Dict::from_content(&content(8, cl), None).unwrap();
        let mut dec = d.decoder();
        // Without threads (wasm32), tests run on one thread and leave its scratch buffer filled.
        SCRATCH.take();
        for typ in [2, 3] {
            let mut b = vec![0];
            block::format::put_uvarint(&mut b, typ << 24 | size as u64);
            b.extend_from_slice(&[0, 1, 0]);
            assert!(d.decode(&mut Vec::new(), &b).is_err());
            assert!(dec.decode(&b).is_err());
            let kept = scratch(|s| s.room.buf.capacity()).max(dec.room.buf.capacity());
            assert!(kept < 32 << 10, "type {typ}: kept {kept} bytes");
        }
        assert!(dec.decode(&[0]).unwrap().is_empty());
        assert!(dec.room.buf[..cl] == *d.content().bytes());
    }

    /// Which content the scratch buffer holds decides where blocks decode.
    #[test]
    fn decode_place() {
        let cl = if cfg!(miri) { 16 << 10 } else { 64 << 10 };
        let [a, b, c] = [3, 4, 5].map(|i| Dict::from_content(&content(i, cl), None).unwrap());
        let small = 1 << 10;
        // The smallest blocks of types 2 and 3 that load.
        let [l2, l3] = [2, 3].map(|t| cl * load_from(t).unwrap() / 16);
        let holds = |s: &Scratch, d: &Dict| s.dict.is_some_and(|t| d.is(&t));
        let mut s = Scratch::default();
        // An empty scratch buffer loads.
        assert!(s.after(&a, small, 3) && holds(&s, &a));
        // Its dictionary, also cloned, decodes after the content at any size.
        assert!(s.after(&a.clone(), 1, 3) && s.after(&a, 1 << 20, 2));
        // Small blocks of another decode in place, until a run of them in a row adds up to the
        // threshold.
        assert!(!s.after(&b, l3 - small, 3) && !s.after(&b, small - 1, 3) && holds(&s, &a));
        assert!(s.after(&b, 1, 3) && holds(&s, &b));
        assert!(!s.after(&a, l3 - 1, 3) && !s.after(&c, small, 3));
        assert!(!s.after(&a, l3 - 1, 3) && holds(&s, &b));
        // From the threshold on, blocks load.
        assert!(!s.after(&c, l3 - 1, 3) && s.after(&a, l3, 3) && holds(&s, &a));
        // The Go loops load blocks of type 2 at any size.
        assert!(l2 == 0 || !s.after(&b, l2 - 1, 2));
        assert!(s.after(&c, l2, 2) && holds(&s, &c));
        // A block of another dictionary ends a run.
        assert!(!s.after(&a, l3 - 1, 3) && s.after(&c, 1, 2) && !s.after(&a, 1, 3));
        // Without content in place, and type 5 always.
        let e = Dict::from_content(&[], None).unwrap();
        assert!(!s.after(&e, 1 << 20, 2) && !s.after(&e, small, 3));
        assert!(!s.after(&c, small, 5) && !s.after(&a, 1 << 20, 5) && holds(&s, &c));
        assert!(s.room.buf[..cl] == *c.content().bytes());
    }
}
