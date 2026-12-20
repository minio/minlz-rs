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

//! Near alignment for `EncodeOptions::near_align` (Go `encode-simd-align.go`).
//!
//! The decoder stores literals and matches 32 bytes at a time, and a match that loads from fewer
//! than 64 bytes back reads bytes of stores that may still be in flight. Many cores, such as
//! Neoverse V2 and V3, forward a store to such a load only when the load starts a multiple of 8
//! bytes from the store; otherwise the load waits until the store is written. When a match would
//! wait, [`Aligner`] looks for the same bytes 64 or more bytes back: the bytes at base-offset were
//! written by an earlier match with offset o, so base-offset-o holds them too. That costs a longer
//! offset, and repeat matches become new offsets.
//!
//! Call contract (Go `emitNear`): [`Aligner::reset`] per block; then, only with near_align, so
//! that it costs nothing without, each match `(off, rep) = choose(..)`, emitted as that, then
//! `add(base, n, off)`.

use super::MAX_LEN;

/// Matches remembered.
const HIST: usize = 16;
/// Earlier matches followed at most.
const HOPS: usize = 6;
/// Offsets from here load no bytes of stores in flight.
const FAR: usize = 64;

/// The largest offset of a new match of 5 bytes with `min_match` step 1 (Go `simdNearOff`).
pub(super) const NEAR_OFF: usize = 1023;

/// Reports whether `min_match` step 1 leaves a new match of n bytes at offset off as literals
/// (Go `simdTooShort`). The short matches that save the least go: a far offset costs more bits.
/// Balanced already limits them by offset.
pub(super) fn too_short(n: usize, off: usize) -> bool {
    n < 5 || n < 6 && off > NEAR_OFF
}

/// The near-align state of a block (Go `nearAligner`).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Aligner {
    hist: [Match; HIST],
    /// Matches added; the newest is `hist[(n-1) % HIST]`.
    n: usize,
    /// The largest offset (`limit_back_ref`).
    limit: usize,
    /// The shortest match that isn't a repeat (`min_match`), 0 for any.
    min_match: usize,
    /// [`too_short`] applies (`min_match` step 1).
    min_near: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct Match {
    start: usize,
    n: usize,
    off: usize,
}

impl Aligner {
    pub(super) fn reset(&mut self, limit: usize, min_match: usize, min_near: bool) {
        (self.n, self.limit, self.min_match, self.min_near) = (0, limit, min_match, min_near);
    }

    /// Records a match of n bytes at start with offset off.
    pub(super) fn add(&mut self, start: usize, n: usize, off: usize) {
        self.hist[self.n % HIST] = Match { start, n, off };
        self.n += 1;
    }

    /// Returns the starts of the two most recent 32 byte stores before the match load of an
    /// operation whose literals start at lit and whose match starts at base, newest first.
    /// The decoder stores 32 bytes at lit even without literals.
    fn stores(&self, lit: usize, base: usize) -> (usize, Option<usize>) {
        let ll = base - lit;
        if ll > 32 {
            let last = lit + 32 * ((ll - 1) / 32);
            return (last, Some(last - 32));
        }
        let s0 = self
            .n
            .checked_sub(1)
            .map(|i| self.hist[i % HIST])
            .filter(|h| h.start + h.n == lit)
            .map(|h| h.start + 32 * (h.n.saturating_sub(1) / 32));
        (lit, s0)
    }

    /// Returns the offset and repeat flag to code a match of n bytes at base with, its literals
    /// from lit, for a match at offset off, or the repeat offset off if rep.
    pub(super) fn choose(
        &self,
        src: &[u8],
        lit: usize,
        base: usize,
        off: usize,
        n: usize,
        rep: bool,
    ) -> (usize, bool) {
        if off >= FAR || off < n || n > MAX_LEN || rep && n < self.min_match {
            return (off, rep);
        }
        let (s1, s0) = self.stores(lit, base);
        if !align_blocked(base - off, s1, s0) {
            return (off, rep);
        }
        let (mut p, mut tot) = (base - off, off);
        for _ in 0..HOPS {
            let Some(h) = (1..=self.n.min(HIST))
                .map(|k| self.hist[(self.n - k) % HIST])
                .find(|h| h.start <= p && p + n <= h.start + h.n)
            else {
                return (off, rep);
            };
            tot += h.off;
            match p.checked_sub(h.off) {
                Some(q) if tot <= self.limit => p = q,
                _ => return (off, rep),
            }
            if tot >= FAR || !align_blocked(p, s1, s0) {
                let same = src.get(base..base + n).is_some_and(|m| *m == src[p..p + n]);
                if same && !(self.min_near && too_short(n, tot)) {
                    return (tot, false);
                }
                return (off, rep);
            }
        }
        (off, rep)
    }
}

/// Reports whether a 32 byte load at src reads a byte whose youngest store, at s1 or the older
/// s0, doesn't start a multiple of 8 bytes before src.
fn align_blocked(src: usize, s1: usize, s0: Option<usize>) -> bool {
    let off8 = |s: usize| src.wrapping_sub(s) & 7 != 0;
    if src < s1 + 32 && s1 < src + 32 && off8(s1) {
        return true;
    }
    // Bytes of s0 that s1 doesn't store again.
    s0.is_some_and(|s0| src < (s0 + 32).min(s1) && s0 < src + 32 && off8(s0))
}

#[cfg(test)]
mod tests {
    use super::super::decode_tests::Rng;
    use super::*;

    /// align_blocked against the byte by byte model: each byte of the 32 byte load comes from its
    /// youngest store, and the load waits if that store doesn't start a multiple of 8 before it.
    #[test]
    #[cfg_attr(miri, ignore = "safe arithmetic, over 7 minutes")]
    fn align_blocked_model() {
        let model = |src: usize, s1: usize, s0: Option<usize>| {
            let off8 = |s: usize| src.wrapping_sub(s) & 7 != 0;
            (src..src + 32).any(|p| {
                if (s1..s1 + 32).contains(&p) {
                    off8(s1)
                } else {
                    s0.is_some_and(|s0| (s0..s0 + 32).contains(&p) && off8(s0))
                }
            })
        };
        const BASE: usize = 200;
        for s1 in BASE - 100..=BASE {
            for s0 in [
                None,
                Some(1),
                Some(7),
                Some(8),
                Some(31),
                Some(32),
                Some(33),
                Some(64),
            ] {
                let s0 = s0.map(|d| s1 - d);
                for src in BASE - 80..BASE {
                    assert_eq!(
                        align_blocked(src, s1, s0),
                        model(src, s1, s0),
                        "align_blocked({src}, {s1}, {s0:?})"
                    );
                }
            }
        }
    }

    /// Moves keep limit_back_ref, and leave repeats shorter than min_match, which a move would
    /// make new offsets, and with min_match step 1 matches of 4 bytes.
    #[test]
    fn near_align_limits() {
        let mut src = vec![0; 400];
        Rng(1).read(&mut src);
        // A match of 20 bytes at offset 90 ends at 300, where one of 8 bytes at offset 10
        // starts. Its load from 290 waits for the store at 300; the same bytes are at 200.
        src.copy_within(190..210, 280);
        src.copy_within(290..298, 300);
        for (limit, min_match, n, min_near, rep, want) in [
            (usize::MAX, 0, 8, false, false, 100),
            (usize::MAX, 0, 8, false, true, 100),
            (99, 0, 8, false, false, 10),
            (usize::MAX, 10, 8, false, true, 10),
            (usize::MAX, 0, 4, false, false, 100),
            (usize::MAX, 0, 4, true, true, 10),
            (usize::MAX, 0, 8, true, true, 100),
        ] {
            let mut a = Aligner::default();
            a.reset(limit, min_match, min_near);
            a.add(280, 20, 90);
            let (off, _) = a.choose(&src, 300, 300, 10, n, rep);
            assert_eq!(
                off, want,
                "limit {limit}, min_match {min_match}, n {n}, min_near {min_near}, rep {rep}"
            );
        }
    }
}
