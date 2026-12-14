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

//! Blocks of type 5 (`SPEC_DICT.md` 2.5), which copy entries of the phrase book of a dictionary,
//! Go's `encode_phrase.go`: the emitters and costs that the classic levels take.

use super::emit::{emit_literal, emit_literal_size_n, emit_repeat};
use super::format::TAG_REPEAT;

/// Writes the literals lits and an operation that copies entry idx in a block of type 5, with the
/// literals fused where a form allows, and returns the number of bytes written. Go's `emitEntry`.
pub(super) fn emit_entry(dst: &mut [u8], lits: &[u8], idx: usize) -> usize {
    let ll = lits.len();
    if ll > 0 && ll <= 4 && idx < 1 << 14 {
        if idx < 64 {
            dst[..2].copy_from_slice(&[25 << 3 | TAG_REPEAT, idx as u8 | ((ll - 1) as u8) << 6]);
            dst[2..2 + ll].copy_from_slice(lits);
            return 2 + ll;
        }
        // Ties with the literals and value 26, and decodes faster.
        dst[0] = 27 << 3 | TAG_REPEAT;
        dst[1..3].copy_from_slice(&((idx | (ll - 1) << 14) as u16).to_le_bytes());
        dst[3..3 + ll].copy_from_slice(lits);
        return 3 + ll;
    }
    let d = emit_literal(dst, lits);
    if idx < 256 {
        dst[d..d + 2].copy_from_slice(&[26 << 3 | TAG_REPEAT, idx as u8]);
        return d + 2;
    }
    dst[d] = 28 << 3 | TAG_REPEAT;
    dst[d + 1..d + 3].copy_from_slice(&(idx as u16).to_le_bytes());
    d + 3
}

/// Returns the size of an operation that copies entry idx after ll literals, with the header of
/// the literals but not the literals. Go's `entryCost`.
pub(super) fn entry_cost(ll: usize, idx: usize) -> usize {
    match (ll, idx) {
        (1..=4, ..64) => 2,
        (1..=4, ..0x4000) => 3,
        (_, ..256) => emit_literal_size_n(ll) + 2,
        _ => emit_literal_size_n(ll) + 3,
    }
}

/// [`emit_repeat`] for blocks of type 5, where a repeat of 26-29 bytes takes two
/// (`SPEC_DICT.md` 2.5). A first part of 22 bytes avoids repeats of 1 and 2 bytes. Go's
/// `emitRepeatT5`.
pub(super) fn emit_repeat_t5(dst: &mut [u8], length: usize) -> usize {
    if length.wrapping_sub(26) < 4 {
        dst[..2].copy_from_slice(&[
            21 << 3 | TAG_REPEAT,
            ((length - 23) as u8) << 3 | TAG_REPEAT,
        ]);
        return 2;
    }
    emit_repeat(dst, length)
}
