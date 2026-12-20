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

//! The steps of the [`EncodeOptions`](crate::EncodeOptions): what each step of an option sets in
//! the SIMD encoder. Go's tables of `encode-simd.go`, and `backRefLimits` of `encode.go`.

use super::MAX_LEN;
use super::encode::{MAX_LONG, TABLE_BITS};

/// The offset below which no_overlap(n) splits the matches that overlap their output. Offsets from
/// 64 are never split. Go's `simdSplitBelow`.
pub(crate) const SPLIT_BELOW: [usize; 4] = [0, 16, MAX_LEN, 64];

/// The split of split_long(n): literal runs and matches of 33 to 32+SPLIT[n] bytes take operations
/// of 32 bytes. n-33 of runs up to 32 wraps above isize::MAX, so they never split. Go's `simdSplit`.
pub(crate) const SPLIT: [usize; 3] = [0, MAX_LEN - 1, isize::MAX as usize];

/// The longest literal run or match of an operation with max_length(n). Go's `simdMaxOps`.
pub(crate) const MAX_OPS: [usize; 4] = [MAX_LONG, 128, 96, 64];

/// Limits of coded streams: coding must save more than save bytes, and take at most bits/8 bits a
/// value. A new table must save tab bytes more than the current table or storing, as tables cost
/// decode time. Go's `simdEntLimit`.
#[derive(Clone, Copy)]
pub(crate) struct EntLimit {
    pub(crate) save: usize,
    pub(crate) bits: usize,
    pub(crate) tab: usize,
}

const fn ent(save: usize, bits: usize, tab: usize) -> EntLimit {
    EntLimit { save, bits, tab }
}

/// The limits of entropy_limit(n). The last stores every stream. Step 1 stores streams that save
/// less than 1/16, as literals of random IDs. Go's `simdEntropyLimit`, whose measurements are there.
pub(crate) const ENTROPY_LIMIT: [EntLimit; 7] = [
    ent(0, 64, TABLE_BITS / 8),
    ent(0, 60, TABLE_BITS / 8),
    ent(256, 56, 128),
    ent(1024, 50, 256),
    ent(2048, 44, 512),
    ent(4096, 38, 1024),
    ent(0, 0, 0),
];

/// What op_cost(n) adds to the cost of an operation, in bits. Go's `simdOpCost`.
pub(crate) const OP_COSTS: [usize; 5] = [0, 4, 8, 16, 32];

/// The largest offsets of limit_back_ref(n). Go's `backRefLimits`.
pub(crate) const BACK_REFS: [usize; 4] = [usize::MAX, 1 << 20, 256 << 10, 64 << 10];

/// The shortest match of min_match(n), or 0. 6 bytes changes little at SuperFast and Fastest, whose
/// hashes take matches of about that length; 8 is the knee at Fastest to Smallest. Step 1 is
/// [`too_short`]. Go's `simdMinMatch`.
pub(crate) const MIN_MATCH: [usize; 6] = [0, 0, 6, 8, 10, 12];

/// The largest offset of a new match of 5 bytes with min_match(1). Go's `simdNearOff`.
pub(crate) const NEAR_OFF: usize = 1023;

/// How much shorter than the min_match length a match at the repeat offset may be: it codes no
/// offset, so it saves more than a new one. Go's `simdMinRepLess`.
pub(crate) const MIN_REP_LESS: usize = 2;

/// Reports whether min_match(1) leaves a new match of n bytes at offset off as literals. The short
/// matches that save the least go: a far offset costs more bits. Balanced already limits them by
/// offset (better_max_off). Go's `simdTooShort`.
#[inline(always)]
#[expect(dead_code, reason = "the parsers take it from a later commit")]
pub(crate) fn too_short(n: usize, off: usize) -> bool {
    n < 5 || n < 6 && off > NEAR_OFF
}
