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

//! What the fuzz targets `dict_parse` and `dict_decode` (`fuzz/`) need of a [`Dict`] beyond its
//! API. Only fuzz builds (`--cfg fuzzing`) have it.

use super::*;
use crate::block::simd::{FORCE_PLACE, decode_simd_dict, simd_header_of};

/// The sections of a dictionary, from [`Dict::fuzz_sections`].
#[doc(hidden)]
pub struct FuzzSections<'a> {
    /// The content.
    pub content: &'a [u8],
    /// The repeat offset that blocks start with.
    pub repeat: usize,
    /// The entries of the phrase book, if the dictionary has one.
    pub entries: Option<Vec<&'a [u8]>>,
    /// The code lengths of the dictionary tables of each stream, in the order of
    /// [`DictInfo::tables`].
    pub tables: [Vec<[u8; 256]>; 5],
}

impl Dict {
    /// Returns the sections of the dictionary, after checking what the decoders rely on, as Go's
    /// `FuzzParseDict` does: the padding after the content and the phrase book, the repeat offset
    /// and the phrase book directory.
    #[doc(hidden)]
    pub fn fuzz_sections(&self) -> FuzzSections<'_> {
        let d = &*self.inner;
        let padded =
            |p: &Padded| p.buf.len() == p.len + PAD && p.buf[p.len..].iter().all(|&b| b == 0);
        let cl = d.content.len;
        assert!(
            cl <= MAX_DICT_CONTENT_SIZE && padded(&d.content),
            "content of {cl} bytes"
        );
        assert!(
            (1..=cl.max(1)).contains(&d.repeat),
            "repeat offset {}",
            d.repeat
        );
        assert!(
            d.comment.len() <= MAX_COMMENT,
            "comment of {} bytes",
            d.comment.len()
        );
        let entries = d.phrases.as_ref().map(|p| {
            assert!(padded(&p.buf), "phrase book padding");
            for (i, &e) in p.dir.iter().enumerate() {
                let (off, n) = ((e & 0xff_ffff) as usize, (e >> 24) as usize);
                assert!(
                    (i < p.count || e == 0) && n <= MAX_ENTRY && off + n <= p.buf.len,
                    "entry {i}: offset {off}, length {n}"
                );
            }
            (0..p.count).map(|i| p.entry(i as u16)).collect()
        });
        FuzzSections {
            content: d.content.bytes(),
            repeat: d.repeat,
            entries,
            tables: d
                .tables
                .as_ref()
                .map_or_else(Default::default, DictTables::lens),
        }
    }

    /// Is [`Dict::decode`], with SIMD blocks of types 2 and 4 forced to decode in place, or after
    /// the content in the scratch buffer of the thread (Go's `dictDecodePlace`).
    #[doc(hidden)]
    pub fn fuzz_decode(&self, dst: &mut Vec<u8>, src: &[u8], in_place: bool) -> Result<(), Error> {
        FORCE_PLACE.set(Some(in_place));
        let res = self.decode(dst, src);
        FORCE_PLACE.set(None);
        res
    }

    /// Appends the decoded form of `src` to `dst`, which must end with the content, as stream
    /// readers decode (the contiguous layout of `SPEC_DICT.md` Appendix B): blocks of types 3 and
    /// 5 with `append_decoded_dict_after_content`, of types 2 and 4 with `decode_simd_dict`,
    /// whose hash of the output it checks. On error `dst` keeps its length.
    ///
    /// # Panics
    /// If `dst` is shorter than the content.
    #[doc(hidden)]
    pub fn fuzz_append_decoded_after_content(
        &self,
        dst: &mut Vec<u8>,
        src: &[u8],
    ) -> Result<(), Error> {
        let Some(b) = self.block_header(src)? else {
            return block::append_decoded(dst, src);
        };
        if b.typ == MINLZ_DICT_BLOCK_TYPE || b.typ == MINLZ_PHRASE_BLOCK_TYPE {
            return block::append_decoded_dict_after_content(dst, self, &b);
        }
        let (size, typ, body) = simd_header_of(b.header, true)?;
        let (cl, start) = (self.content_size(), dst.len());
        assert!(start >= cl, "dst holds no content of {cl} bytes");
        dst.resize(start + size, 0);
        let phrases = typ == SIMD_PHRASE_BLOCK_TYPE;
        match decode_simd_dict(&mut dst[start - cl..], body, self, phrases, false, true) {
            Ok(h) => {
                assert_eq!(h, xxh3::hash(&dst[start..]), "hash of the output");
                Ok(())
            }
            Err(e) => {
                dst.truncate(start);
                Err(e)
            }
        }
    }
}
