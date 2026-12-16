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

use super::MAX_BLOCK_SIZE;
use super::dict::{DictWalker, RefDict};
use super::simd::lits;

struct NoWalker;

impl DictWalker for NoWalker {}

/// A reference decoder of MinLZ blocks (type 0), as specified in SPEC.md. `src` is the block,
/// including its indicator byte. It is not optimized for speed, but for readability.
pub fn decode_block(src: &[u8]) -> Result<Vec<u8>, String> {
    decode_type0(src, &mut NoWalker)
}

/// [`decode_block`], and reports the operations of the block to `w`.
pub(super) fn decode_type0(src: &[u8], w: &mut dyn DictWalker) -> Result<Vec<u8>, String> {
    let Some((&first, mut src)) = src.split_first() else {
        return Err("src length is zero".into());
    };
    if first != 0 {
        return Err("first byte is not 0".into());
    }
    // The single byte 0 is the empty block (SPEC.md 1.0).
    if src.is_empty() {
        return Ok(Vec::new());
    }
    // The decoded size, a uvarint that must not exceed 8 MiB at any byte.
    let mut size = 0u64;
    for i in 0.. {
        if i == 10 {
            return Err("invalid destination size".into());
        }
        let Some((&v, rest)) = src.split_first() else {
            return Err("unable to read length".into());
        };
        if i == 9 && v > 1 {
            // The value doesn't fit in 64 bits.
            return Err("invalid destination size".into());
        }
        size |= u64::from(v & 0x7f) << (7 * i);
        if size > MAX_BLOCK_SIZE as u64 {
            return Err("invalid destination size".into());
        }
        src = rest;
        if v & 0x80 == 0 {
            break;
        }
    }
    let size = size as usize;
    // A size of 0 holds the bytes after it as they are, at least one (SPEC.md 1.1).
    if size == 0 {
        if src.is_empty() {
            return Err("size 0 without literals".into());
        }
        if src.len() > MAX_BLOCK_SIZE {
            return Err(format!("{} literals above 8 MiB", src.len()));
        }
        lits(w, 0, src.len());
        return Ok(src.to_vec());
    }
    if size < src.len() {
        return Err(format!("decompressed smaller than compressed size {size}"));
    }
    decode_minlz(src, size, None, false, w)
}

/// The rest of a block, read from its start.
struct Input<'a>(&'a [u8]);

impl<'a> Input<'a> {
    /// Reads `n` bytes.
    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (b, rest) = self.0.split_at(n);
        self.0 = rest;
        Some(b)
    }

    /// Reads a value of `n` bytes, little endian.
    fn le(&mut self, n: usize) -> Option<usize> {
        Some(
            self.bytes(n)?
                .iter()
                .rev()
                .fold(0, |v, &b| v << 8 | b as usize),
        )
    }
}

/// Decodes `src`, a MinLZ block after its header, to `want` bytes. With a dictionary `d`, the output
/// follows its content and the repeat offset starts at the dictionary's. With `entries`, a type 5
/// block, repeat length values 25-28 copy entries of its phrase book (SPEC_DICT.md 2.1, 2.5). It
/// reports the operations to `w`.
pub(super) fn decode_minlz(
    src: &[u8],
    want: usize,
    d: Option<&RefDict>,
    entries: bool,
    w: &mut dyn DictWalker,
) -> Result<Vec<u8>, String> {
    let mut src = Input(src);
    // The offset of repeats: 1, or the dictionary's (SPEC.md 2.2, SPEC_DICT.md 2.1).
    let (content, mut offset) = d.map_or((&[][..], 1), |d| (&d.content[..], d.repeat));
    let base = content.len();
    // The content comes first, so the offset check below counts positions from its start.
    let limit = base + want;
    let mut dst = Vec::with_capacity(limit);
    dst.extend_from_slice(content);
    let fits = |dst: &Vec<u8>, n: usize| n < MAX_BLOCK_SIZE && dst.len() + n <= limit;
    while let Some(v) = src.le(1) {
        let (tag, value) = (v & 3, v >> 2);
        let length;
        match tag {
            0 => {
                let repeat = value & 1 != 0;
                let value = value >> 1;
                if repeat && entries && (25..=28).contains(&value) {
                    // In type 5, repeat length values 25-28 copy an entry, after up to 4 literals.
                    let (num, nlits) = match value {
                        25 => src.le(1).map(|n| (n & 63, (n >> 6) + 1)),
                        26 => src.le(1).map(|n| (n, 0)),
                        27 => src.le(2).map(|n| (n & 0x3fff, (n >> 14) + 1)),
                        _ => src.le(2).map(|n| (n, 0)),
                    }
                    .ok_or_else(|| {
                        format!(
                            "entry, length value {value}: unable to read its number at dst pos {}",
                            dst.len()
                        )
                    })?;
                    if nlits > 0 {
                        let input = src.bytes(nlits).ok_or_else(|| {
                            format!(
                                "entry, length value {value}: unable to read its literals at dst pos {}",
                                dst.len()
                            )
                        })?;
                        if !fits(&dst, nlits) {
                            return Err(format!(
                                "entry, length value {value}: literal output size exceeded at dst pos {}",
                                dst.len()
                            ));
                        }
                        lits(w, dst.len() - base, nlits);
                        dst.extend_from_slice(input);
                    }
                    // Numbers from the count up copy nothing, as entries of length 0 do.
                    let entry = d
                        .and_then(|d| d.entries.as_ref()?.get(num))
                        .map_or(&[][..], |e| &e[..]);
                    if !fits(&dst, entry.len()) {
                        return Err(format!(
                            "entry {num} of {} bytes exceeds dst size at dst pos {}",
                            entry.len(),
                            dst.len()
                        ));
                    }
                    w.entry(dst.len() - base, num);
                    dst.extend_from_slice(entry);
                    continue;
                }
                length = match value {
                    0..=28 => value + 1,
                    _ => {
                        30 + src.le(value - 28).ok_or_else(|| {
                            format!(
                                "lit tag {value}: unable to read length at dst pos {}",
                                dst.len()
                            )
                        })?
                    }
                };
                if !repeat {
                    if !fits(&dst, length) {
                        return Err(format!(
                            "literal length {length} exceed destination at dst pos {}",
                            dst.len()
                        ));
                    }
                    let input = src.bytes(length).ok_or_else(|| {
                        format!(
                            "literal length {length} exceed source at dst pos {}",
                            dst.len()
                        )
                    })?;
                    lits(w, dst.len() - base, length);
                    dst.extend_from_slice(input);
                    continue;
                }
                // A repeat copies from the offset of the copy before.
            }
            1 => {
                // Copy1: bits 2-5 the length, bits 6-7 and the next byte the offset (SPEC.md 2.3).
                let lo = src.le(1).ok_or_else(|| {
                    format!("copy 1: unable to read offset at dst pos {}", dst.len())
                })?;
                offset = (lo << 2 | value >> 4) + 1;
                length = if value & 15 == 15 {
                    18 + src.le(1).ok_or_else(|| {
                        format!("copy 1: unable to read length at dst pos {}", dst.len())
                    })?
                } else {
                    (value & 15) + 4
                };
            }
            2 => {
                // Copy2 (SPEC.md 2.4).
                offset = 64
                    + src.le(2).ok_or_else(|| {
                        format!("copy 2: unable to read offset at dst pos {}", dst.len())
                    })?;
                length = match value {
                    0..=60 => value + 4,
                    _ => {
                        64 + src.le(value - 60).ok_or_else(|| {
                            format!(
                                "copy 2.{value}: unable to read length at dst pos {}",
                                dst.len()
                            )
                        })?
                    }
                };
            }
            _ => {
                // Fused copy2 or copy3, with fused literals (SPEC.md 2.5).
                let mut nlits = (value >> 1) & 3;
                if value & 1 == 0 {
                    offset = 64
                        + src.le(2).ok_or_else(|| {
                            format!(
                                "copy 2, fused: unable to read offset at dst pos {}",
                                dst.len()
                            )
                        })?;
                    length = (value >> 3) + 4;
                    nlits += 1;
                } else {
                    // The 32 bits of the tag, without the 2 bits of the tag type.
                    let v = value
                        | src.le(3).ok_or_else(|| {
                            format!("copy 3: unable to read value at dst pos {}", dst.len())
                        })? << 6;
                    offset = (v >> 9) + 65536;
                    length = match (v >> 3) & 63 {
                        c @ 0..=60 => c + 4,
                        c => {
                            64 + src.le(c - 60).ok_or_else(|| {
                                format!(
                                    "copy 3.{}: unable to read length at dst pos {}",
                                    c - 32,
                                    dst.len()
                                )
                            })?
                        }
                    };
                }
                if nlits > 0 {
                    let input = src.bytes(nlits).ok_or_else(|| {
                        format!(
                            "copy 3: unable to read extra literals at dst pos {}",
                            dst.len()
                        )
                    })?;
                    if !fits(&dst, nlits) {
                        return Err(format!(
                            "copy 3: extra literal output size exceeded at dst pos {}",
                            dst.len()
                        ));
                    }
                    lits(w, dst.len() - base, nlits);
                    dst.extend_from_slice(input);
                }
            }
        }
        if !fits(&dst, length) {
            return Err(format!(
                "copy length {length} exceeds dst size at dst pos {}",
                dst.len()
            ));
        }
        if offset > dst.len() {
            return Err(format!(
                "copy offset {offset} exceeds dst size {}",
                dst.len()
            ));
        }
        w.copy(dst.len() - base, length, offset, tag == 0);
        // Byte by byte, so a copy may overlap its output.
        let from = dst.len() - offset;
        for i in 0..length {
            dst.push(dst[from + i]);
        }
    }
    if dst.len() != limit {
        return Err(format!(
            "mismatching output size, got {}, want {want}",
            dst.len() - base
        ));
    }
    Ok(dst.split_off(base))
}

#[cfg(test)]
mod tests {
    use crate::Level;
    use crate::reference::decode_block_dict;

    /// Decodes the blocks of the encoders of this crate and changed copies of them, as the main
    /// decoder does: the same output, or an error from both.
    #[test]
    #[cfg_attr(miri, ignore = "thousands of decodes, no unsafe code")]
    fn reference_minlz_vs_main() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        // Text with repeats, then random bytes.
        let mut src = Vec::new();
        while src.len() < 60_000 {
            src.extend(format!("line {}: {:x}\n", src.len(), rnd() % 4096).into_bytes());
        }
        src.extend((0..20_000).map(|_| rnd() as u8));
        let levels = [
            Level::SuperFast,
            Level::Fastest,
            Level::Balanced,
            Level::Smallest,
            Level::Ultra,
            Level::BalancedSimd,
        ];
        for level in levels {
            for n in [0, 1, 100, 5000, src.len()] {
                let mut blk = Vec::new();
                crate::encode(&mut blk, &src[..n], level).unwrap();
                assert_eq!(
                    decode_block_dict(&blk, None).as_deref(),
                    Ok(&src[..n]),
                    "{level:?}, {n} bytes"
                );
                if blk.len() < 2 {
                    continue;
                }
                for i in 0..300 {
                    let mut m = blk.clone();
                    let pos = (rnd() % m.len() as u64) as usize;
                    if i % 10 == 0 {
                        m.truncate(pos);
                    } else {
                        m[pos] ^= 1 + (rnd() % 255) as u8;
                    }
                    let mut want = Vec::new();
                    let want = crate::decode(&mut want, &m).map(|_| want);
                    let got = decode_block_dict(&m, None);
                    match (&got, &want) {
                        (Ok(g), Ok(w)) => assert!(g == w, "{level:?}, {n} bytes: outputs differ"),
                        (Err(_), Err(_)) => {}
                        _ => panic!(
                            "{level:?}, {n} bytes, {m:x?}: reference {:?}, main {:?}",
                            got.map(|g| g.len()),
                            want.map(|w| w.len())
                        ),
                    }
                }
            }
        }
    }
}
