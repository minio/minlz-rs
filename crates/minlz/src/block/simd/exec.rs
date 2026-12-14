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

//! The operation loops of SIMD blocks, Go's `simdExecGo`, `simdExecFlatGo`, `simdDeltaRef` and
//! `simdExecExact` (`decode-simd.go`), and their dispatch by CPU tier (`decode_amd64.go`,
//! `decode_arm64.go`, `decode_other.go`).
//!
//! # Memory rules
//!
//! The fast loops ([`Tier::exec`], [`Tier::exec_flat`]) copy literals, matches and delta references
//! in blocks of 32 bytes, so they read and write past the bytes an operation needs. The decoder
//! keeps these rules for every block, valid or not, and the vector loops may rely on them. For a
//! run of operations of a [`Chunk`] from stream positions `cur` (0 for [`Tier::exec`]):
//!
//! 1. **Output slack.** The operations end at least [`SLACK`](super::SLACK) bytes before `dst.len()`:
//!    [`Chunk::run`] splits a chunk so, and [`exec_exact`] runs the operations after the split.
//!    A fast loop writes at most `SLACK` bytes past the end of an operation, and nothing before
//!    `st[0]`.
//! 2. **Literals.** `lits` is readable `SLACK` bytes past the last literal the operations use.
//!    A chunk uses at most the sum of its literal lengths, plus 255 for each literal escape.
//!    The decoder passes its literal buffer, which holds the block's size plus
//!    [`PAD`](super::PAD) bytes. When one run of stored literal blocks holds every literal the
//!    chunk can use, and [`PAD`](super::PAD) bytes follow them, the decoder passes the literal
//!    section from that run on instead.
//! 3. **Streams stay readable past their values.** `tok` is readable 7 tokens past the last
//!    operation run (Go's NEON batches read 8 tokens), `ll` and `offc` 8 bytes past the last value
//!    the operations use, and `raw` 8 bytes from byte `pos >> 3` of each bit position `pos` the
//!    run reaches, so `bits / 8 + 8` bytes in all. `esc` only needs its values.
//!    The decoder gives more: decoded streams sit in buffers with at least [`PAD`](super::PAD) bytes after
//!    their values, and stored streams are slices to the end of the block, which has at least
//!    9 bytes after the data of any chunk (its 6 or more record bytes, the reverse varint after
//!    the records, the literal section and the reverse varint that ends the block).
//!    The bytes past the values are arbitrary: they must not change the output. The Go loops
//!    read the literal length and offset symbol of every operation and mask them.
//! 4. **Offsets are clamped** to the output position, so matches and delta references never
//!    reach before `dst[0]`.
//! 5. **Output past the position** is initialized but arbitrary: past `st[0]`, `dst` holds what
//!    the caller's buffer held or zeroes ([`decode_at`](super::decode_at)), and the writes of
//!    rule 1. The fast loops may load those bytes, but only into output that later operations
//!    overwrite.
//!
//! The Go loops here index slices, so a broken rule panics instead of reaching out of bounds. The
//! tests run every tier on buffers that end where the rules say (Go's `TestSIMDExec`).
//!
//! # State
//!
//! `st` holds the output position, the literal position, the repeat offset and an error flag.
//! The loops set the flag for a match longer than [`MAX_LEN`] at an offset below `MAX_LEN`
//! (after clamping, and raising for the no-overlap flag), which `SPEC_SIMD.md` 4.3 forbids;
//! they still run such a match, within the rules above.
//!
//! In blocks with a dictionary (`SPEC_DICT.md` 2.1), positions count from the start of the
//! content, which dst holds before the output, so the loops above run them unchanged. Only
//! [`exec_ent`] runs entries and the content in place, outside dst; it also sets the flag for a
//! match at position 0, as [`exec_exact`] does, and for an operation that ends past dst.

use super::decode::Chunk;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use super::exec_avx2::{
    exec_avx2, exec_delta_avx2, exec_flat_avx2, exec_flat_delta_avx2, ll_stats_avx2,
    off_stats_avx2, tok_stats_avx2,
};
use super::{MAX_LEN, MAX_LONG, OFF_TAB, SLACK};
use crate::dict::Phrases;
#[cfg(any(test, fuzzing))]
use crate::pivco::kernel::Tier as PivcoTier;

/// How the x86 exec loops handle escaped lengths (Go's generator parameter `simdEsc`): they
/// branch out of the loop for each escape (Go `simdEscBranch`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(super) const ESC_BRANCH: u8 = 0;
/// For chunks without escapes: the loops have no escape checks (Go `simdEscNone`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(super) const ESC_NONE: u8 = 1;
/// AVX-512 only, for chunks with many escapes, see [`Tier::many_esc`] (Go `simdEscWide`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(super) const ESC_WIDE: u8 = 2;

/// The exec loops and stats of a CPU tier: Go's `cpu` flags that `simdExec`, `simdExecFlat`
/// and the stats dispatch on. A vector tier whose loops aren't built for the target runs the Go
/// loops, and [`Tier::usable`] reports it unusable so tests don't run them twice.
///
/// A vector tier's arms call `#[target_feature]` loops without checking the CPU again, so a
/// vector variant may only run on a CPU with its features, as [`Tier::best`] and [`Tier::tiers`]
/// check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tier {
    /// The Go loops and the SWAR stats, on every CPU.
    Go,
    /// AVX2 and BMI2 on x86-64 (Go `cpu.AVX2`).
    Avx2,
    /// AVX-512 on x86-64 (Go `cpu.AVX512`).
    Avx512,
    /// [`Tier::Avx512`] with the kernels for chunks with many escapes on every chunk (Go
    /// `simdTiers`' avx512esc), see [`Tier::many_esc`].
    #[allow(dead_code, reason = "only tests and fuzzing run it, as Go's simdTiers")]
    Avx512Esc,
    /// The per-operation NEON loops on aarch64 (Go `cpu.NEON` without `simdBatchNEON`).
    #[allow(dead_code, reason = "only tests and fuzzing run it, as Go's simdTiers")]
    Neon,
    /// The batched NEON loops on aarch64 (Go `simdBatchNEON`).
    NeonBatch,
}

#[cfg(any(test, fuzzing))]
thread_local! {
    static FORCED: core::cell::Cell<Option<(Tier, PivcoTier)>> =
        const { core::cell::Cell::new(None) };
}

/// Runs f once per usable tier and pivco tier, with the decodes of this thread forced to them
/// (Go `simdTiers`, which only varies the tier). Tests that pass the tier to the loops themselves
/// need only [`Tier::tiers`].
#[cfg(test)]
pub(crate) fn simd_tiers(mut f: impl FnMut(Tier, PivcoTier)) {
    for t in Tier::tiers() {
        for p in PivcoTier::tiers() {
            forced(t, p, || f(t, p));
        }
    }
}

/// Runs f once per usable tier, with the decodes of this thread forced to it and to the pivco
/// tier of its instruction set, as Go's `FuzzDecodeSIMD` pairs them. That runs every tier of
/// both: the pivco tier only changes how the streams are decoded, not what the exec loops get,
/// so the other pairs of [`simd_tiers`] would only slow the fuzz targets.
#[cfg(fuzzing)]
pub(crate) fn fuzz_tiers(mut f: impl FnMut(Tier, PivcoTier)) {
    for t in Tier::tiers() {
        let p = match t {
            Tier::Go => PivcoTier::Generic,
            Tier::Avx2 => PivcoTier::Avx2,
            Tier::Avx512 | Tier::Avx512Esc => PivcoTier::Avx512,
            Tier::Neon | Tier::NeonBatch => PivcoTier::Neon,
        };
        // The kernels of a tier the CPU lacks run the generic ones. Tests can't check this:
        // cpu::Disabled of another test may hide a tier while they run.
        assert!(PivcoTier::tiers().contains(&p), "{t:?}: no pivco {p:?}");
        forced(t, p, || f(t, p));
    }
}

/// Runs f with the decodes of this thread forced to t and p. It panics unless the last pivco
/// block f decoded was set to run p, as Go's `simdTier` checks the tier of its coders.
#[cfg(any(test, fuzzing))]
fn forced(t: Tier, p: PivcoTier, f: impl FnOnce()) {
    use crate::pivco::RAN;
    FORCED.set(Some((t, p)));
    RAN.set(None);
    f();
    FORCED.set(None);
    let ran = RAN.get();
    assert!(
        ran.is_none_or(|r| r == p),
        "{t:?}: pivco {ran:?} ran, forced {p:?}"
    );
}

/// The pivco tier [`simd_tiers`] or `fuzz_tiers` forces. Without it, a decoder keeps the pivco
/// tier it took on first use, and the thread's decoder outlives their rounds.
#[cfg(any(test, fuzzing))]
pub(super) fn forced_pivco() -> Option<PivcoTier> {
    FORCED.get().map(|(_, p)| p)
}

/// The signature of the AVX2 and NEON exec loops, Go's
/// `simdExecAVX2(dst, lits, tok, ll, offc, raw, esc *byte, n int, st *[4]int)`: `exec_avx2`,
/// `exec_delta_avx2`, `exec_neon`, `exec_delta_neon`, `exec_batch_neon` and
/// `exec_batch_delta_neon`. They run the first n operations of a chunk, from the start of its
/// streams, as [`exec_go`] does (the delta variants for chunks with delta literals).
///
/// # Safety
///
/// The CPU has the features of the loop's tier, and the pointers come from `dst`, `lits` and the
/// streams of a [`Chunk`] that keep the [memory rules](self) for these operations.
pub(super) type ExecFn = unsafe fn(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    esc: *const u8,
    n: usize,
    st: &mut [usize; 4],
);

/// [`ExecFn`] of the AVX-512 loops, Go's `simdExecAVX512`: `exec_avx512` and `exec_delta_avx512`.
/// `nraw` is the readable size of `raw`.
///
/// # Safety
///
/// As for [`ExecFn`].
pub(super) type ExecRawFn = unsafe fn(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    nraw: usize,
    esc: *const u8,
    n: usize,
    st: &mut [usize; 4],
);

/// The signature of the AVX2 and NEON exec loops for chunks with the no-overlap flag, Go's
/// `simdExecFlatAVX2(dst, lits, tok, ll, offc, raw, esc *byte, n, pos int, st *[4]int)`:
/// `exec_flat_avx2`, `exec_flat_delta_avx2`, `exec_flat_neon`, `exec_flat_delta_neon`,
/// `exec_batch_flat_neon` and `exec_batch_flat_delta_neon`. They run n operations as
/// [`exec_flat_go`] does, from `tok`, `ll`, `offc` and `esc` at the operation's stream positions
/// and from bit `pos` of `raw`. The operations start at output position [`MAX_LEN`] or later.
///
/// # Safety
///
/// As for [`ExecFn`].
pub(super) type ExecFlatFn = unsafe fn(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    esc: *const u8,
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
);

/// [`ExecFlatFn`] of the AVX-512 loops, Go's `simdExecFlatAVX512`: `exec_flat_avx512` and
/// `exec_flat_delta_avx512`. `nraw` is the readable size of `raw` from its start, not from `pos`.
///
/// # Safety
///
/// As for [`ExecFn`].
pub(super) type ExecFlatRawFn = unsafe fn(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    nraw: usize,
    esc: *const u8,
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
);

/// The token stats of a vector tier over all of `b` (Go `simdTokStatsAVX2` and friends):
/// the summed match length codes, the operations with literals, the repeats and the escaped
/// matches, and whether every token is at most 135. Go's AVX2 and AVX-512 loops count literals
/// twice and escapes four times, which [`Tier::tok_stats_asm`] undoes.
///
/// # Safety
///
/// The CPU has the features of the tier. AVX2 takes a multiple of 32 bytes, NEON a multiple of
/// 16 bytes, AVX-512 any length above 0.
#[allow(dead_code, reason = "the signature of the vector tiers")]
pub(super) type TokStatsFn = unsafe fn(b: &[u8]) -> (usize, usize, usize, usize, bool);

/// The literal length stats of a vector tier over all of `b` (Go `simdLLStatsAVX2`): the sum of
/// the bytes, how many are 33, and whether every byte is 1 to 33. The sum must be exact for
/// any bytes, as escapes are summed with it. Lengths as for [`TokStatsFn`].
///
/// # Safety
///
/// As for [`TokStatsFn`].
#[allow(dead_code, reason = "the signature of the vector tiers")]
pub(super) type LLStatsFn = unsafe fn(b: &[u8]) -> (usize, usize, bool);

/// The offset symbol stats of a vector tier over all of `b`, and whether every byte is 1 to 175.
/// Go's AVX2 and AVX-512 loops return the sum of `b >> 3` and how often it is 0, which
/// [`Tier::off_stats_asm`] turns into raw bits; NEON returns the raw bits and 0. Lengths as for
/// [`TokStatsFn`].
///
/// # Safety
///
/// As for [`TokStatsFn`].
#[allow(dead_code, reason = "the signature of the vector tiers")]
pub(super) type OffStatsFn = unsafe fn(b: &[u8]) -> (usize, usize, bool);

impl Tier {
    /// Every usable tier, the Go loops first, as Go's `simdTiers` runs them.
    #[cfg_attr(not(test), allow(dead_code, reason = "for tests"))]
    pub(crate) fn tiers() -> Vec<Tier> {
        [
            Tier::Go,
            Tier::Avx2,
            Tier::Avx512,
            Tier::Avx512Esc,
            Tier::Neon,
            Tier::NeonBatch,
        ]
        .into_iter()
        .filter(|t| t.usable())
        .collect()
    }

    /// The tier Go dispatches to on this CPU.
    pub(crate) fn best() -> Tier {
        [Tier::Avx512, Tier::Avx2, Tier::NeonBatch]
            .into_iter()
            .find(|t| t.usable())
            .unwrap_or(Tier::Go)
    }

    /// The tier of the decodes of this thread: [`Tier::best`], or in tests and fuzz targets the
    /// tier [`simd_tiers`] or `fuzz_tiers` forces.
    pub(crate) fn current() -> Tier {
        #[cfg(any(test, fuzzing))]
        if let Some((t, _)) = FORCED.get() {
            return t;
        }
        Tier::best()
    }

    /// Reports whether the loops of the tier exist and the CPU has their features. Miri gets
    /// the Go loops only.
    pub(crate) fn usable(self) -> bool {
        match self {
            Tier::Go => true,
            Tier::Avx2 => crate::cpu::has(crate::cpu::AVX2),
            Tier::Avx512 | Tier::Avx512Esc => crate::cpu::has(crate::cpu::AVX512),
            // cpu.rs detects NEON only where exec_neon is built.
            Tier::Neon | Tier::NeonBatch => crate::cpu::has(crate::cpu::NEON),
        }
    }

    /// Reports whether the AVX-512 kernels for chunks with many escapes run c (Go
    /// `simdManyEsc`): at least 1/8 of its operations have an escaped length. They save the
    /// branches of lengths 33 to 64, but their 64-byte copies cost more than that in chunks of
    /// short operations, which have few escapes. Tests and fuzzing pick the kernels by tier
    /// instead, as Go's `simdTiers` does with `simdEscKernel`, so both kernels run every chunk:
    /// [`Tier::Avx512Esc`] always, [`Tier::Avx512`] never.
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    fn many_esc(self, c: &Chunk) -> bool {
        if cfg!(any(test, fuzzing)) {
            return self == Tier::Avx512Esc;
        }
        c.n_esc * 8 >= c.n_tok
    }

    /// Runs the first n operations of c (Go `simdExec`). See [`exec_go`].
    ///
    /// # Safety
    ///
    /// The CPU has the tier's features (as [`Tier::best`] and [`Tier::tiers`] ensure), c's counts
    /// are at least what its first n tokens read (as `tok_stats`, `ll_stats` and `off_stats`
    /// count them), and the operations keep [memory rules](self) 1 and 2. The vector loops trust
    /// all three; the Go loops panic.
    pub(super) unsafe fn exec(
        self,
        dst: &mut [u8],
        lits: &[u8],
        c: &Chunk,
        n: usize,
        st: &mut [usize; 4],
    ) {
        match self {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx512 | Tier::Avx512Esc => {
                use super::exec_avx512::{exec_avx512, exec_delta_avx512};
                let f: ExecRawFn = match (self.many_esc(c), c.n_esc == 0, c.delta) {
                    (true, _, true) => exec_delta_avx512::<ESC_WIDE>,
                    (true, _, false) => exec_avx512::<ESC_WIDE>,
                    (false, true, true) => exec_delta_avx512::<ESC_NONE>,
                    (false, true, false) => exec_avx512::<ESC_NONE>,
                    (false, false, true) => exec_delta_avx512::<ESC_BRANCH>,
                    (false, false, false) => exec_avx512::<ESC_BRANCH>,
                };
                // SAFETY: the caller keeps the CPU and memory rules (see # Safety).
                unsafe { exec_raw_vec(f, dst, lits, c, n, st) }
            }
            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
            Tier::Avx512 | Tier::Avx512Esc => exec_go(dst, lits, c, n, st),
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx2 => {
                let f: ExecFn = match (c.n_esc == 0, c.delta) {
                    (true, true) => exec_delta_avx2::<ESC_NONE>,
                    (true, false) => exec_avx2::<ESC_NONE>,
                    (false, true) => exec_delta_avx2::<ESC_BRANCH>,
                    (false, false) => exec_avx2::<ESC_BRANCH>,
                };
                // SAFETY: as for Avx512.
                unsafe { exec_vec(f, dst, lits, c, n, st) }
            }
            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
            Tier::Avx2 => exec_go(dst, lits, c, n, st),
            #[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
            Tier::NeonBatch | Tier::Neon => {
                use super::exec_neon::*;
                let f: ExecFn = match (self, c.delta) {
                    (Tier::NeonBatch, true) => exec_batch_delta_neon,
                    (Tier::NeonBatch, false) => exec_batch_neon,
                    (_, true) => exec_delta_neon,
                    (_, false) => exec_neon,
                };
                // SAFETY: as for Avx512.
                unsafe { exec_vec(f, dst, lits, c, n, st) }
            }
            #[cfg(not(all(target_arch = "aarch64", target_endian = "little", not(miri))))]
            Tier::NeonBatch | Tier::Neon => exec_go(dst, lits, c, n, st),
            Tier::Go => exec_go(dst, lits, c, n, st),
        }
    }

    /// Runs operations k0 to k of c, which has the no-overlap flag, from stream positions cur
    /// (Go `simdExecFlat`). See [`exec_flat_go`].
    ///
    /// # Safety
    ///
    /// As for [`Tier::exec`] with operations 0 to k, and cur are the stream positions after
    /// operations 0 to k0 (see [`Chunk::head`]). The vector loops read from cur unchecked.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn exec_flat(
        self,
        dst: &mut [u8],
        lits: &[u8],
        c: &Chunk,
        k0: usize,
        k: usize,
        cur: [usize; 4],
        st: &mut [usize; 4],
    ) {
        match self {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx512 | Tier::Avx512Esc => {
                use super::exec_avx512::{exec_flat_avx512, exec_flat_delta_avx512};
                let f: ExecFlatRawFn = match (self.many_esc(c), c.n_esc == 0, c.delta) {
                    (true, _, true) => exec_flat_delta_avx512::<ESC_WIDE>,
                    (true, _, false) => exec_flat_avx512::<ESC_WIDE>,
                    (false, true, true) => exec_flat_delta_avx512::<ESC_NONE>,
                    (false, true, false) => exec_flat_avx512::<ESC_NONE>,
                    (false, false, true) => exec_flat_delta_avx512::<ESC_BRANCH>,
                    (false, false, false) => exec_flat_avx512::<ESC_BRANCH>,
                };
                // SAFETY: the caller keeps the CPU and memory rules (see # Safety).
                unsafe { exec_flat_raw_vec(f, dst, lits, c, k0, k, cur, st) }
            }
            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
            Tier::Avx512 | Tier::Avx512Esc => exec_flat_go(dst, lits, c, k0, k, cur, st),
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx2 => {
                let f: ExecFlatFn = match (c.n_esc == 0, c.delta) {
                    (true, true) => exec_flat_delta_avx2::<ESC_NONE>,
                    (true, false) => exec_flat_avx2::<ESC_NONE>,
                    (false, true) => exec_flat_delta_avx2::<ESC_BRANCH>,
                    (false, false) => exec_flat_avx2::<ESC_BRANCH>,
                };
                // SAFETY: as in exec.
                unsafe { exec_flat_vec(f, dst, lits, c, k0, k, cur, st) }
            }
            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
            Tier::Avx2 => exec_flat_go(dst, lits, c, k0, k, cur, st),
            #[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
            Tier::NeonBatch | Tier::Neon => {
                use super::exec_neon::*;
                let f: ExecFlatFn = match (self, c.delta) {
                    (Tier::NeonBatch, true) => exec_batch_flat_delta_neon,
                    (Tier::NeonBatch, false) => exec_batch_flat_neon,
                    (_, true) => exec_flat_delta_neon,
                    (_, false) => exec_flat_neon,
                };
                // SAFETY: as in exec.
                unsafe { exec_flat_vec(f, dst, lits, c, k0, k, cur, st) }
            }
            #[cfg(not(all(target_arch = "aarch64", target_endian = "little", not(miri))))]
            Tier::NeonBatch | Tier::Neon => exec_flat_go(dst, lits, c, k0, k, cur, st),
            Tier::Go => exec_flat_go(dst, lits, c, k0, k, cur, st),
        }
    }

    /// Returns the statistics of a prefix of tok and its length (Go `simdTokStatsAsm`):
    /// the summed match length codes, the operations with literals, the repeats and the escaped
    /// matches. ok is false if the prefix has a token above 135. See `tok_stats`.
    /// A vector arm runs only when the CPU has the tier's features, so any tier is safe to pass:
    /// without them the prefix is empty.
    pub(super) fn tok_stats_asm(self, _tok: &[u8]) -> (usize, usize, usize, usize, usize, bool) {
        match self {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx512 | Tier::Avx512Esc if self.usable() && !_tok.is_empty() => {
                // SAFETY: the guard checked the CPU features.
                let (out, lit, rep, esc, ok) =
                    unsafe { super::exec_avx512::tok_stats_avx512(_tok) };
                (out, lit >> 1, rep, esc >> 2, _tok.len(), ok)
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx2 if self.usable() => {
                let n = _tok.len() & !31;
                if n == 0 {
                    return (0, 0, 0, 0, 0, true);
                }
                // SAFETY: the guard checked the CPU features, AVX2 and BMI2.
                let (out, lit, rep, esc, ok) = unsafe { tok_stats_avx2(&_tok[..n]) };
                (out, lit >> 1, rep, esc >> 2, n, ok)
            }
            Tier::Avx2 | Tier::Avx512 | Tier::Avx512Esc => (0, 0, 0, 0, 0, true),
            #[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
            Tier::NeonBatch | Tier::Neon if self.usable() => {
                let n = _tok.len() & !15;
                // SAFETY: the guard checked the CPU features.
                let (out, lit, rep, esc, ok) =
                    unsafe { super::exec_neon::tok_stats_neon(&_tok[..n]) };
                (out, lit, rep, esc, n, ok)
            }
            Tier::NeonBatch | Tier::Neon | Tier::Go => (0, 0, 0, 0, 0, true),
        }
    }

    /// Returns the sum and escapes of a prefix of ll and its length (Go `simdLLStatsAsm`).
    /// ok is false if the prefix has a length outside 1-33; the sum is exact regardless.
    /// See `ll_stats`.
    pub(super) fn ll_stats_asm(self, _ll: &[u8]) -> (usize, usize, usize, bool) {
        match self {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx512 | Tier::Avx512Esc if self.usable() && !_ll.is_empty() => {
                // SAFETY: as in tok_stats_asm.
                let (sum, n_esc, ok) = unsafe { super::exec_avx512::ll_stats_avx512(_ll) };
                (sum, n_esc, _ll.len(), ok)
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx2 if self.usable() => {
                let n = _ll.len() & !31;
                if n == 0 {
                    return (0, 0, 0, true);
                }
                // SAFETY: as in tok_stats_asm.
                let (sum, n_esc, ok) = unsafe { ll_stats_avx2(&_ll[..n]) };
                (sum, n_esc, n, ok)
            }
            Tier::Avx2 | Tier::Avx512 | Tier::Avx512Esc => (0, 0, 0, true),
            #[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
            Tier::NeonBatch | Tier::Neon if self.usable() => {
                let n = _ll.len() & !15;
                // SAFETY: as in tok_stats_asm.
                let (sum, esc, ok) = unsafe { super::exec_neon::ll_stats_neon(&_ll[..n]) };
                (sum, esc, n, ok)
            }
            Tier::NeonBatch | Tier::Neon | Tier::Go => (0, 0, 0, true),
        }
    }

    /// Returns the raw bits of a prefix of offc and its length (Go `simdOffStatsAsm`).
    /// ok is false if the prefix has a symbol outside 1-175. See `off_stats`.
    pub(super) fn off_stats_asm(self, _offc: &[u8]) -> (usize, usize, bool) {
        match self {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx512 | Tier::Avx512Esc if self.usable() && !_offc.is_empty() => {
                // SAFETY: as in tok_stats_asm.
                let (sum, zeros, ok) = unsafe { super::exec_avx512::off_stats_avx512(_offc) };
                (sum + zeros - _offc.len(), _offc.len(), ok)
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx2 if self.usable() => {
                let n = _offc.len() & !31;
                if n == 0 {
                    return (0, 0, true);
                }
                // SAFETY: as in tok_stats_asm.
                let (sum, zeros, ok) = unsafe { off_stats_avx2(&_offc[..n]) };
                // Go's sum - n + zeros, ordered so it can't underflow: each byte adds to one.
                (sum + zeros - n, n, ok)
            }
            Tier::Avx2 | Tier::Avx512 | Tier::Avx512Esc => (0, 0, true),
            #[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
            Tier::NeonBatch | Tier::Neon if self.usable() => {
                let n = _offc.len() & !15;
                // SAFETY: as in tok_stats_asm.
                let (bits, _, ok) = unsafe { super::exec_neon::off_stats_neon(&_offc[..n]) };
                (bits, n, ok)
            }
            Tier::NeonBatch | Tier::Neon | Tier::Go => (0, 0, true),
        }
    }
}

impl Chunk<'_> {
    /// Reports whether the streams are readable as the [memory rules](self) need for any run of
    /// the chunk's operations. The vector loops check it before they run.
    pub(super) fn readable(&self) -> bool {
        self.n_tok + 7 <= self.tok.len()
            && self.n_ll + 8 <= self.ll.len()
            && self.n_off + 8 <= self.offc.len()
            && self.n_esc <= self.esc.len()
            && self.bits / 8 + 8 <= self.raw.len()
    }
}

/// Runs the vector loop f on the first n operations of c, as [`Tier::exec`] does.
///
/// # Safety
///
/// The CPU has the features of f's tier, and the operations keep memory rules 1 and 2: they
/// end at least `SLACK` bytes before the end of dst, and lits is readable `SLACK` bytes past
/// their literals. [`Chunk::run`] splits chunks for rule 1, and the decoder passes lits as rule 2
/// says. c's counts are at least what its operations read. Rule 3 is checked here against those
/// counts; rule 4 is the loops' own.
#[allow(dead_code, reason = "called by the vector tiers")]
pub(super) unsafe fn exec_vec(
    f: ExecFn,
    dst: &mut [u8],
    lits: &[u8],
    c: &Chunk,
    n: usize,
    st: &mut [usize; 4],
) {
    assert!(n <= c.n_tok && c.readable() && st[1] <= lits.len() && st[0] <= dst.len());
    // SAFETY: the pointers cover their slices, which keep the memory rules: the streams are
    // checked above against c's counts, and the counts, dst and lits are the caller's (see
    // # Safety).
    unsafe {
        f(
            dst.as_mut_ptr(),
            lits.as_ptr(),
            c.tok.as_ptr(),
            c.ll.as_ptr(),
            c.offc.as_ptr(),
            c.raw.as_ptr(),
            c.esc.as_ptr(),
            n,
            st,
        )
    }
}

/// [`exec_vec`] for the AVX-512 loops.
///
/// # Safety
///
/// As for [`exec_vec`].
#[allow(dead_code, reason = "called by the vector tiers")]
pub(super) unsafe fn exec_raw_vec(
    f: ExecRawFn,
    dst: &mut [u8],
    lits: &[u8],
    c: &Chunk,
    n: usize,
    st: &mut [usize; 4],
) {
    assert!(n <= c.n_tok && c.readable() && st[1] <= lits.len() && st[0] <= dst.len());
    // SAFETY: as in exec_vec.
    unsafe {
        f(
            dst.as_mut_ptr(),
            lits.as_ptr(),
            c.tok.as_ptr(),
            c.ll.as_ptr(),
            c.offc.as_ptr(),
            c.raw.as_ptr(),
            c.raw.len(),
            c.esc.as_ptr(),
            n,
            st,
        )
    }
}

/// Runs the vector loop f on operations k0 to k of c from stream positions cur, as
/// [`Tier::exec_flat`] does.
///
/// # Safety
///
/// As for [`exec_vec`] with operations 0 to k, and cur are the stream positions after
/// operations 0 to k0 (see [`Chunk::head`]).
#[allow(dead_code, reason = "called by the vector tiers")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_flat_vec(
    f: ExecFlatFn,
    dst: &mut [u8],
    lits: &[u8],
    c: &Chunk,
    k0: usize,
    k: usize,
    cur: [usize; 4],
    st: &mut [usize; 4],
) {
    assert!(k0 <= k && k <= c.n_tok && c.readable() && st[1] <= lits.len() && st[0] <= dst.len());
    assert!(cur[0] <= c.n_ll && cur[1] <= c.n_off && cur[2] <= c.n_esc && cur[3] <= c.bits);
    // SAFETY: as in exec_vec; the stream positions are inside the streams.
    unsafe {
        f(
            dst.as_mut_ptr(),
            lits.as_ptr(),
            c.tok[k0..].as_ptr(),
            c.ll[cur[0]..].as_ptr(),
            c.offc[cur[1]..].as_ptr(),
            c.raw.as_ptr(),
            c.esc[cur[2]..].as_ptr(),
            k - k0,
            cur[3],
            st,
        )
    }
}

/// [`exec_flat_vec`] for the AVX-512 loops.
///
/// # Safety
///
/// As for [`exec_flat_vec`].
#[allow(dead_code, reason = "called by the vector tiers")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_flat_raw_vec(
    f: ExecFlatRawFn,
    dst: &mut [u8],
    lits: &[u8],
    c: &Chunk,
    k0: usize,
    k: usize,
    cur: [usize; 4],
    st: &mut [usize; 4],
) {
    assert!(k0 <= k && k <= c.n_tok && c.readable() && st[1] <= lits.len() && st[0] <= dst.len());
    assert!(cur[0] <= c.n_ll && cur[1] <= c.n_off && cur[2] <= c.n_esc && cur[3] <= c.bits);
    // SAFETY: as in exec_flat_vec.
    unsafe {
        f(
            dst.as_mut_ptr(),
            lits.as_ptr(),
            c.tok[k0..].as_ptr(),
            c.ll[cur[0]..].as_ptr(),
            c.offc[cur[1]..].as_ptr(),
            c.raw.as_ptr(),
            c.raw.len(),
            c.esc[cur[2]..].as_ptr(),
            k - k0,
            cur[3],
            st,
        )
    }
}

#[inline(always)]
pub(super) fn load64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

#[inline(always)]
fn load256(b: &[u8], i: usize) -> [u8; 32] {
    b[i..i + 32].try_into().unwrap()
}

#[inline(always)]
fn store256(b: &mut [u8], i: usize, v: [u8; 32]) {
    b[i..i + 32].copy_from_slice(&v);
}

/// Returns the nb raw bits of raw at bit pos.
#[inline(always)]
fn raw_bits(raw: &[u8], pos: usize, nb: usize) -> usize {
    ((load64(raw, pos >> 3) >> (pos & 7)) & ((1 << nb) - 1)) as usize
}

/// Runs the first n operations of c (Go `simdExecGo`).
/// They must end at least [`SLACK`](super::SLACK) bytes before the end of dst.
pub(super) fn exec_go(dst: &mut [u8], lits: &[u8], c: &Chunk, n: usize, st: &mut [usize; 4]) {
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let (mut li, mut oi, mut gi, mut pos) = (0, 0, 0, 0);
    for &t in &c.tok[..n] {
        let lit = (t as usize >> 1) & 1;
        let nrep = (t as usize & 1) ^ 1;
        let mut ll = c.ll[li] as usize & lit.wrapping_neg();
        li += lit;
        let ot = OFF_TAB[c.offc[oi] as usize];
        oi += nrep;
        let nb = (ot >> 24) as usize;
        let o = (ot & 0xffffff) as usize + raw_bits(c.raw, pos, nb);
        pos += nb & nrep.wrapping_neg();
        let mut lv = load256(lits, l);
        if c.delta {
            delta_ref(&mut lv, dst, d, last.min(d));
        }
        store256(dst, d, lv);
        if ll > MAX_LEN {
            ll += c.esc[gi] as usize;
            gi += 1;
            for j in (32..ll).step_by(32) {
                store256(dst, d + j, load256(lits, l + j));
            }
        }
        d += ll;
        l += ll;
        if nrep != 0 {
            last = o;
        }
        let r = last.min(d);
        let mut ml = (t >> 2) as usize;
        if ml > MAX_LEN {
            ml += c.esc[gi] as usize;
            gi += 1;
            if r < MAX_LEN {
                st[3] = 1;
            }
        }
        if r < ml.min(MAX_LEN) {
            for j in 0..ml {
                dst[d + j] = dst[d - r + j];
            }
        } else {
            for j in (0..ml.max(1)).step_by(32) {
                store256(dst, d + j, load256(dst, d - r + j));
            }
        }
        d += ml;
    }
    st[..3].copy_from_slice(&[d, l, last]);
}

/// Runs operations k0 to k of c, which has the no-overlap flag, from stream positions cur
/// (Go `simdExecFlatGo`). They must end at least [`SLACK`](super::SLACK) bytes before the end of dst, and
/// start at [`MAX_LEN`] or later.
pub(super) fn exec_flat_go(
    dst: &mut [u8],
    lits: &[u8],
    c: &Chunk,
    k0: usize,
    k: usize,
    cur: [usize; 4],
    st: &mut [usize; 4],
) {
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let [mut li, mut oi, mut gi, mut pos] = cur;
    for &t in &c.tok[k0..k] {
        let lit = (t as usize >> 1) & 1;
        let nrep = (t as usize & 1) ^ 1;
        let mut ll = c.ll[li] as usize & lit.wrapping_neg();
        li += lit;
        let ot = OFF_TAB[c.offc[oi] as usize];
        oi += nrep;
        let nb = (ot >> 24) as usize;
        let o = (ot & 0xffffff) as usize + raw_bits(c.raw, pos, nb);
        pos += nb & nrep.wrapping_neg();
        let mut lv = load256(lits, l);
        if c.delta {
            // The references are raised to 32 as well, and d is at least 32, so they don't repeat.
            let rf = load256(dst, d - last.max(MAX_LEN).min(d));
            for (v, r) in lv.iter_mut().zip(rf) {
                *v = v.wrapping_add(r);
            }
        }
        store256(dst, d, lv);
        if ll > MAX_LEN {
            ll += c.esc[gi] as usize;
            gi += 1;
            for j in (32..ll).step_by(32) {
                store256(dst, d + j, load256(lits, l + j));
            }
        }
        d += ll;
        l += ll;
        if nrep != 0 {
            last = o;
        }
        let mut ml = (t >> 2) as usize;
        // The raised offset is at least min(ml, 32), as d is.
        let r = last.max(ml.min(MAX_LEN)).min(d);
        if ml > MAX_LEN {
            ml += c.esc[gi] as usize;
            gi += 1;
        }
        for j in (0..ml.max(1)).step_by(32) {
            store256(dst, d + j, load256(dst, d - r + j));
        }
        d += ml;
    }
    st[..3].copy_from_slice(&[d, l, last]);
}

/// Adds the delta references of literals at d to lv, for repeat offset r (Go `simdDeltaRef`).
fn delta_ref(lv: &mut [u8; 32], dst: &[u8], d: usize, r: usize) {
    if r >= 32 {
        for (v, x) in lv.iter_mut().zip(load256(dst, d - r)) {
            *v = v.wrapping_add(x);
        }
        return;
    }
    // r is only 0 at position 0, where dst[0] is 0.
    let (rs, r) = (d - r, r.max(1));
    let mut k = 0;
    for v in lv.iter_mut() {
        *v = v.wrapping_add(dst[rs + k]);
        k += 1;
        if k == r {
            k = 0;
        }
    }
}

/// Runs operations k to end of c, from stream positions cur (Go `simdExecExact`).
/// It writes nothing past the operations.
pub(super) fn exec_exact(
    dst: &mut [u8],
    lits: &[u8],
    c: &Chunk,
    k: usize,
    end: usize,
    cur: [usize; 4],
    st: &mut [usize; 4],
) {
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let [mut li, mut oi, mut gi, mut pos] = cur;
    for &t in &c.tok[k..end] {
        if t & 2 != 0 {
            let mut ll = c.ll[li] as usize;
            li += 1;
            if ll > MAX_LEN {
                ll += c.esc[gi] as usize;
                gi += 1;
            }
            dst[d..d + ll].copy_from_slice(&lits[l..l + ll]);
            let r = if c.flat {
                last.max(MAX_LEN).min(d)
            } else {
                last.min(d)
            };
            if c.delta && r > 0 {
                for j in 0..ll.min(32) {
                    dst[d + j] = dst[d + j].wrapping_add(dst[d - r + j % r]);
                }
            }
            d += ll;
            l += ll;
        }
        if t & 1 == 0 {
            let ot = OFF_TAB[c.offc[oi] as usize];
            oi += 1;
            let nb = (ot >> 24) as usize;
            last = (ot & 0xffffff) as usize + raw_bits(c.raw, pos, nb);
            pos += nb;
        }
        let mut ml = (t >> 2) as usize;
        let r = if c.flat {
            last.max(ml.min(MAX_LEN)).min(d)
        } else {
            last.min(d)
        };
        if ml > MAX_LEN {
            ml += c.esc[gi] as usize;
            gi += 1;
            if r < MAX_LEN {
                st[3] = 1;
            }
        }
        // A match at position 0, which blocks without content can have, is invalid
        // (SPEC_DICT.md 2.1).
        if r == 0 && ml > 0 {
            st[3] = 1;
        }
        if r >= ml {
            dst.copy_within(d - r..d - r + ml, d);
        } else {
            for j in 0..ml {
                dst[d + j] = dst[d - r + j];
            }
        }
        d += ml;
    }
    st[..3].copy_from_slice(&[d, l, last]);
}

/// The output of a block (Go `simdWin`): position p is `dst[p - o]`. With the content in place,
/// o is its size, and the positions before o are in cont. Otherwise cont is empty and o 0.
struct Win<'a> {
    dst: &'a mut [u8],
    cont: &'a [u8],
    o: usize,
}

impl Win<'_> {
    /// Returns the byte at position p.
    fn at(&self, p: usize) -> u8 {
        if p < self.o {
            self.cont[p]
        } else {
            self.dst[p - self.o]
        }
    }

    /// Returns the 32 bytes from position p, which must be at least 32 bytes before the end of
    /// dst.
    fn load(&self, p: usize) -> [u8; 32] {
        if p >= self.o {
            return load256(self.dst, p - self.o);
        }
        if p + 32 <= self.o {
            return load256(self.cont, p);
        }
        let mut v = [0u8; 32];
        let n = self.o - p;
        v[..n].copy_from_slice(&self.cont[p..]);
        v[n..].copy_from_slice(&self.dst[..32 - n]);
        v
    }

    /// Adds the delta references of literals at d to lv, for repeat offset r above 0.
    fn delta_ref(&self, lv: &mut [u8; 32], d: usize, r: usize) {
        if r >= 32 {
            for (v, x) in lv.iter_mut().zip(self.load(d - r)) {
                *v = v.wrapping_add(x);
            }
            return;
        }
        let mut k = 0;
        for v in lv.iter_mut() {
            *v = v.wrapping_add(self.at(d - r + k));
            k += 1;
            if k == r {
                k = 0;
            }
        }
    }
}

/// Runs the operations of c in a block of type 4, with the entries of book (`SPEC_DICT.md` 2.4),
/// or in a block whose content cont stays in place: dst then holds the output from position
/// `cont.len()` on (Go `simdExecEnt`). Otherwise cont is empty, and dst holds all positions.
///
/// The lengths of entries are only known as they run, so it flags an operation that would end
/// past dst. Operations that start far enough from the end copy 32 bytes at a time, and entries
/// 64, from `book.book()`, which has 64 readable bytes after each entry; the others copy exactly.
/// It writes nothing past dst, and nothing before the position.
///
/// Without content, operations without output can start at position 0, and the 64-byte stores
/// of an empty entry overwrite position 0. Those at position 0 need no 0 there: their delta
/// references (r = 0) are 0, and a match there is an error.
pub(super) fn exec_ent(
    dst: &mut [u8],
    cont: &[u8],
    lits: &[u8],
    c: &Chunk,
    book: Option<&Phrases>,
    st: &mut [usize; 4],
) {
    let o = cont.len();
    let end = o + dst.len();
    let w = Win { dst, cont, o };
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let (mut li, mut oi, mut gi, mut pos) = (0, 0, 0, 0);
    for &t in &c.tok[..c.n_tok] {
        // Literals and a match of up to MAX_LONG bytes each, rounded up to 32.
        let fast = d + 2 * MAX_LONG + SLACK <= end;
        let mut ll = 0;
        if t & 2 != 0 {
            ll = c.ll[li] as usize;
            li += 1;
            if ll > MAX_LEN {
                ll += c.esc[gi] as usize;
                gi += 1;
            }
        }
        let r = if c.flat {
            last.max(MAX_LEN).min(d)
        } else {
            last.min(d)
        };
        if fast {
            let mut lv = load256(lits, l);
            if c.delta && r > 0 {
                w.delta_ref(&mut lv, d, r);
            }
            store256(w.dst, d - o, lv);
            for j in (32..ll).step_by(32) {
                store256(w.dst, d - o + j, load256(lits, l + j));
            }
        } else {
            if d + ll > end {
                st[3] = 1;
                break;
            }
            w.dst[d - o..d - o + ll].copy_from_slice(&lits[l..l + ll]);
            if c.delta && r > 0 {
                for j in 0..ll.min(MAX_LEN) {
                    let x = w.at(d - r + j % r);
                    w.dst[d - o + j] = w.dst[d - o + j].wrapping_add(x);
                }
            }
        }
        d += ll;
        l += ll;
        let mut ml = (t >> 2) as usize;
        if ml > MAX_LEN + 1 {
            // An entry: the raw bits of its number, and no offset or escape. The repeat offset
            // stays.
            let book = book.expect("only the stats of type 4 blocks pass entry tokens");
            let nb = ml - 34;
            let e = book.dir()[(1 << nb) - 1 + raw_bits(c.raw, pos, nb)] as usize;
            pos += nb;
            let (from, m, buf) = (e & 0xffffff, e >> 24, book.book());
            if fast {
                store256(w.dst, d - o, load256(buf, from));
                store256(w.dst, d - o + 32, load256(buf, from + 32));
            } else {
                if d + m > end {
                    st[3] = 1;
                    break;
                }
                w.dst[d - o..d - o + m].copy_from_slice(&buf[from..from + m]);
            }
            d += m;
            continue;
        }
        if t & 1 == 0 {
            let ot = OFF_TAB[c.offc[oi] as usize];
            oi += 1;
            let nb = (ot >> 24) as usize;
            last = (ot & 0xffffff) as usize + raw_bits(c.raw, pos, nb);
            pos += nb;
        }
        let r = if c.flat {
            last.max(ml.min(MAX_LEN)).min(d)
        } else {
            last.min(d)
        };
        if ml > MAX_LEN {
            ml += c.esc[gi] as usize;
            gi += 1;
            if r < MAX_LEN {
                st[3] = 1;
            }
        }
        if r == 0 && ml > 0 {
            st[3] = 1;
        }
        if fast && r >= ml.min(MAX_LEN) {
            for j in (0..ml).step_by(32) {
                let v = w.load(d - r + j);
                store256(w.dst, d - o + j, v);
            }
        } else if d + ml > end {
            st[3] = 1;
        } else {
            for j in 0..ml {
                w.dst[d - o + j] = w.at(d - r + j);
            }
        }
        if st[3] != 0 {
            break;
        }
        d += ml;
    }
    st[..3].copy_from_slice(&[d, l, last]);
}
