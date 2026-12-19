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
//! content, which dst holds before the output, so the loops above run them unchanged. Chunks
//! with entries and blocks with the content in place, outside dst, run in [`exec_ent`] and the
//! entry loops of [`Tier::exec_ent_asm`]; they also set the flag for a match at position 0, as
//! [`exec_exact`] does, and for an operation that ends past dst.
//!
//! # The entry loops
//!
//! The entry loops (Go `simdExecEnt*`, `simdExecReloc*`) run chunks of blocks of type 4 and,
//! relocating, chunks of blocks whose content stays in place, as [`exec_ent`] does. Entries
//! copy 64 bytes from the phrase book ([`Book`]), and copies from the content read up to
//! [`PAD`] bytes past it, which [`Ctx::cont`](super::decode::Ctx) holds. The
//! loops stop before an operation that could write at position `end` or later; their escaped
//! matches end exactly, and escaped literals run only where they and 64 bytes after them stay
//! before `end`. [`Chunk::run_ent`] gives them `end` or, where the chunk's output is known to
//! end [`SLACK`] bytes before dst does, an unlimited one (rule 1). They read the streams as the
//! rules above say, and no more than [`exec_ent`] would: literal lengths from 33 up take an
//! escape (in the AVX-512 loops only 33 does, and longer ones stay shorter than [`exec_ent`]
//! makes them), tokens from 136 up are entries, and entry numbers index the directory under its
//! mask, so any token byte stays inside it.

use super::decode::{Chunk, Ctx};
#[cfg(all(target_arch = "x86_64", not(miri)))]
use super::exec_avx2::{
    exec_avx2, exec_delta_avx2, exec_flat_avx2, exec_flat_delta_avx2, ll_stats_avx2,
    off_stats_avx2, tok_stats_avx2,
};
use super::{MAX_LEN, MAX_LONG, OFF_TAB, SLACK};
use crate::dict::{PAD, Phrases};
#[cfg(any(test, fuzzing))]
use crate::pivco::kernel::Tier as PivcoTier;

/// A phrase book as the loops read it (Go `dictPhrases`): entry e is the `dir[e & mask] >> 24`
/// bytes at `buf[dir[e & mask] & 0xffffff..]`. [`PAD`] bytes of buf are readable at every
/// offset in dir, which the 64-byte copies of entries rely on.
#[derive(Clone, Copy)]
pub(crate) struct Book<'a> {
    pub(super) buf: &'a [u8],
    pub(super) dir: &'a [u32],
    /// One less than the size of dir, which is a power of 2: entry numbers above it come from
    /// tokens that the stats reject, and wrap.
    pub(super) mask: usize,
}

impl<'a> Book<'a> {
    /// The book the relocating loops get for blocks of type 2, which have no entries: every
    /// number is the empty entry at offset 0.
    pub(super) const EMPTY: Book<'static> = Book {
        buf: &[0; PAD],
        dir: &[0],
        mask: 0,
    };

    pub(crate) fn new(p: &'a Phrases) -> Self {
        Book {
            buf: p.book(),
            dir: p.dir(),
            mask: 0xffff,
        }
    }

    /// The book of p read from buf, `p.book()` or a copy of it, which tests place against guard
    /// pages.
    pub(crate) fn at(p: &'a Phrases, buf: &'a [u8]) -> Self {
        assert_eq!(buf.len(), p.book().len());
        Book {
            buf,
            ..Book::new(p)
        }
    }

    /// Returns the offset and length of entry e.
    #[inline(always)]
    pub(super) fn entry(&self, e: usize) -> (usize, usize) {
        let v = self.dir[e & self.mask] as usize;
        (v & 0xffffff, v >> 24)
    }
}

/// The end that lets the entry loops run every operation (Go `simdUnlimited`), far past any
/// block. [`Chunk::run_ent`] passes it only for operations that end [`SLACK`] bytes before dst.
pub(super) const UNLIMITED: usize = usize::MAX >> 2;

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
    /// The SIMD128 loops on wasm32 (`-C target-feature=+simd128`).
    Wasm,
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
            Tier::Wasm => PivcoTier::Wasm,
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

/// The signature of the AVX2, NEON and wasm entry loops (Go `simdEntSig`): `exec_ent_avx2` and
/// friends, `exec_reloc_avx2` and friends, and their NEON and wasm counterparts. They run up to n
/// operations of a chunk from the stream positions at tok, ll, offc and esc and from bit pos of
/// raw, and return how many they ran: they stop before an operation that could write at
/// position end or later. dst is the output, which starts at position cl: with the content in
/// place, cl is its size and cont holds it, with [`PAD`] readable bytes after it, which the
/// relocating loops read; the others have cl 0 and don't use cont. Entries are those of book,
/// dir and mask (see [`Book`]).
///
/// # Safety
///
/// The CPU has the features of the loop's tier; the pointers come from dst, lits, the streams of
/// a [`Chunk`] and a [`Book`], and keep the [memory rules](self) of the entry loops for these
/// operations: their writes stay below position end, or with an end past dst, the operations
/// end [`SLACK`] bytes before it. With the no-overlap flag, they start at position [`MAX_LEN`]
/// or later.
pub(super) type EntFn = unsafe fn(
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
    book: *const u8,
    dir: *const u32,
    mask: usize,
    end: usize,
    cont: *const u8,
    cl: usize,
) -> usize;

/// [`EntFn`] of the AVX-512 entry loops, Go's `simdExecEntAVX512` and friends, which have no
/// relocating variants: `nraw` is the readable size of raw from its start, and the output starts
/// at position 0.
///
/// # Safety
///
/// As for [`EntFn`]. The batches without checks raise the offsets of runs with the no-overlap
/// flag to 32 and don't clamp them to the position, so those runs must start at [`MAX_LEN`] or
/// later.
pub(super) type EntRawFn = unsafe fn(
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
    book: *const u8,
    dir: *const u32,
    mask: usize,
    end: usize,
) -> usize;

/// The entry stats of a vector tier over all of `b` (Go `simdEntStatsAVX2` and friends): the
/// summed match length codes, twice the operations with literals, the repeats, the escaped
/// matches, the entries (tokens from 136 on) and their summed codes, and whether every token is
/// at most 199 and no entry has bit 0. Lengths as for [`TokStatsFn`].
///
/// # Safety
///
/// As for [`TokStatsFn`].
#[allow(dead_code, reason = "the signature of the vector tiers")]
pub(super) type EntStatsFn =
    unsafe fn(b: &[u8]) -> (usize, usize, usize, usize, usize, usize, bool);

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
            Tier::Wasm,
        ]
        .into_iter()
        .filter(|t| t.usable())
        .collect()
    }

    /// The tier Go dispatches to on this CPU.
    pub(crate) fn best() -> Tier {
        [Tier::Avx512, Tier::Avx2, Tier::NeonBatch, Tier::Wasm]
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
            Tier::Wasm => crate::cpu::has(crate::cpu::WASM_SIMD),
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
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_pointer_width = "64",
                not(miri)
            ))]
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
            #[cfg(not(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_pointer_width = "64",
                not(miri)
            )))]
            Tier::NeonBatch | Tier::Neon => exec_go(dst, lits, c, n, st),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            Tier::Wasm => {
                use super::exec_wasm::{exec_delta_wasm, exec_wasm};
                let f: ExecFn = if c.delta { exec_delta_wasm } else { exec_wasm };
                // SAFETY: the caller keeps the CPU and memory rules (see # Safety).
                unsafe { exec_vec(f, dst, lits, c, n, st) }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
            Tier::Wasm => exec_go(dst, lits, c, n, st),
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
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_pointer_width = "64",
                not(miri)
            ))]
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
            #[cfg(not(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_pointer_width = "64",
                not(miri)
            )))]
            Tier::NeonBatch | Tier::Neon => exec_flat_go(dst, lits, c, k0, k, cur, st),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            Tier::Wasm => {
                use super::exec_wasm::{exec_flat_delta_wasm, exec_flat_wasm};
                let f: ExecFlatFn = if c.delta {
                    exec_flat_delta_wasm
                } else {
                    exec_flat_wasm
                };
                // SAFETY: as in exec.
                unsafe { exec_flat_vec(f, dst, lits, c, k0, k, cur, st) }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
            Tier::Wasm => exec_flat_go(dst, lits, c, k0, k, cur, st),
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
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_pointer_width = "64",
                not(miri)
            ))]
            Tier::NeonBatch | Tier::Neon if self.usable() => {
                let n = _tok.len() & !15;
                // SAFETY: the guard checked the CPU features.
                let (out, lit, rep, esc, ok) =
                    unsafe { super::exec_neon::tok_stats_neon(&_tok[..n]) };
                (out, lit, rep, esc, n, ok)
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            Tier::Wasm if self.usable() => super::exec_wasm::tok_stats(_tok),
            Tier::NeonBatch | Tier::Neon | Tier::Wasm | Tier::Go => (0, 0, 0, 0, 0, true),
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
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_pointer_width = "64",
                not(miri)
            ))]
            Tier::NeonBatch | Tier::Neon if self.usable() => {
                let n = _ll.len() & !15;
                // SAFETY: as in tok_stats_asm.
                let (sum, esc, ok) = unsafe { super::exec_neon::ll_stats_neon(&_ll[..n]) };
                (sum, esc, n, ok)
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            Tier::Wasm if self.usable() => super::exec_wasm::ll_stats(_ll),
            Tier::NeonBatch | Tier::Neon | Tier::Wasm | Tier::Go => (0, 0, 0, true),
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
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_pointer_width = "64",
                not(miri)
            ))]
            Tier::NeonBatch | Tier::Neon if self.usable() => {
                let n = _offc.len() & !15;
                // SAFETY: as in tok_stats_asm.
                let (bits, _, ok) = unsafe { super::exec_neon::off_stats_neon(&_offc[..n]) };
                (bits, n, ok)
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            Tier::Wasm if self.usable() => super::exec_wasm::off_stats(_offc),
            Tier::NeonBatch | Tier::Neon | Tier::Wasm | Tier::Go => (0, 0, true),
        }
    }

    /// Returns the statistics of a prefix of tok, the tokens of a chunk of a block of type 4,
    /// and its length (Go `simdEntStatsAsm`). See `ent_stats`. The counts are only meaningful
    /// if ok.
    #[allow(clippy::type_complexity)]
    pub(super) fn ent_stats_asm(
        self,
        _tok: &[u8],
    ) -> (usize, usize, usize, usize, usize, usize, usize, bool) {
        let s: Option<(usize, (usize, usize, usize, usize, usize, usize, bool))> = match self {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx512 | Tier::Avx512Esc if self.usable() && !_tok.is_empty() => {
                // SAFETY: the guard checked the CPU features.
                Some((_tok.len(), unsafe {
                    super::exec_avx512::ent_stats_avx512(_tok)
                }))
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx2 if self.usable() && _tok.len() >= 32 => {
                let n = _tok.len() & !31;
                // SAFETY: the guard checked the CPU features, AVX2 and BMI2.
                Some((n, unsafe { super::exec_avx2::ent_stats_avx2(&_tok[..n]) }))
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_pointer_width = "64",
                not(miri)
            ))]
            Tier::NeonBatch | Tier::Neon if self.usable() && _tok.len() >= 16 => {
                let n = _tok.len() & !15;
                // SAFETY: the guard checked the CPU features.
                Some((n, unsafe { super::exec_neon::ent_stats_neon(&_tok[..n]) }))
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            Tier::Wasm if self.usable() && _tok.len() >= 16 => {
                let n = _tok.len() & !15;
                Some((n, super::exec_wasm::ent_stats(&_tok[..n])))
            }
            _ => None,
        };
        let Some((n, (codes, lit, rep, esc, ent, entc, ok))) = s else {
            return (0, 0, 0, 0, 0, 0, 0, true);
        };
        if !ok {
            // Entries with bit 0 count as repeats too, so n - rep - ent can be negative.
            return (0, 0, 0, 0, 0, 0, n, false);
        }
        (
            codes - entc,
            lit >> 1,
            n - rep - ent,
            esc,
            ent,
            entc - 34 * ent,
            n,
            ok,
        )
    }

    /// Runs operations k to n of c from stream positions cur with the entry loops of the tier,
    /// and returns where they stopped: before an operation that could write at position end or
    /// later (Go `simdEntAsm`). They run none on the Go tier. AVX-512 has entry loops
    /// for contiguous blocks only, and runs the AVX2 loops with the content in place, as Go does.
    /// See [`exec_ent`].
    ///
    /// # Safety
    ///
    /// The CPU has the tier's features, c's counts are at least what its tokens read (as the
    /// stats count them), cur are the stream positions after its first k operations, and the
    /// operations keep the memory rules of the entry loops (see the [module docs](self)): lits
    /// is readable [`SLACK`] bytes past their literals, and their writes stay below position end,
    /// or with an end past dst, they end [`SLACK`] bytes before it. Chunks with the no-overlap
    /// flag run from position [`MAX_LEN`] on ([`Chunk::run_ent`] runs the head in [`exec_ent`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn exec_ent_asm(
        self,
        dst: &mut [u8],
        cx: &Ctx,
        lits: &[u8],
        c: &Chunk,
        k: usize,
        n: usize,
        cur: [usize; 4],
        end: usize,
        st: &mut [usize; 4],
    ) -> usize {
        if k >= n {
            return k;
        }
        let _ = (&dst, cx, lits, c, cur, end, &st);
        match self {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx512 | Tier::Avx512Esc if cx.cont.is_none() => {
                use super::exec_avx512::*;
                let f: EntRawFn = match (c.flat, c.delta) {
                    (true, true) => exec_ent_flat_delta_avx512,
                    (true, false) => exec_ent_flat_avx512,
                    (false, true) => exec_ent_delta_avx512,
                    (false, false) => exec_ent_avx512,
                };
                // SAFETY: the caller keeps the CPU and memory rules (see # Safety).
                k + unsafe { exec_ent_raw_vec(f, dst, cx, lits, c, k, n, cur, end, st) }
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Tier::Avx2 | Tier::Avx512 | Tier::Avx512Esc => {
                use super::exec_avx2::*;
                let f: EntFn = match (cx.cont.is_some(), c.flat, c.delta) {
                    (true, true, true) => exec_reloc_flat_delta_avx2,
                    (true, true, false) => exec_reloc_flat_avx2,
                    (true, false, true) => exec_reloc_delta_avx2,
                    (true, false, false) => exec_reloc_avx2,
                    (false, true, true) => exec_ent_flat_delta_avx2,
                    (false, true, false) => exec_ent_flat_avx2,
                    (false, false, true) => exec_ent_delta_avx2,
                    (false, false, false) => exec_ent_avx2,
                };
                // SAFETY: as above. AVX-512 CPUs have AVX2 and BMI2.
                k + unsafe { exec_ent_vec(f, dst, cx, lits, c, k, n, cur, end, st) }
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_pointer_width = "64",
                not(miri)
            ))]
            Tier::NeonBatch | Tier::Neon => {
                use super::exec_neon::*;
                let f: EntFn = match (cx.cont.is_some(), c.flat, c.delta) {
                    (true, true, true) => exec_reloc_flat_delta_neon,
                    (true, true, false) => exec_reloc_flat_neon,
                    (true, false, true) => exec_reloc_delta_neon,
                    (true, false, false) => exec_reloc_neon,
                    (false, true, true) => exec_ent_flat_delta_neon,
                    (false, true, false) => exec_ent_flat_neon,
                    (false, false, true) => exec_ent_delta_neon,
                    (false, false, false) => exec_ent_neon,
                };
                // SAFETY: as above.
                k + unsafe { exec_ent_vec(f, dst, cx, lits, c, k, n, cur, end, st) }
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            Tier::Wasm => {
                use super::exec_wasm::*;
                let f: EntFn = match (cx.cont.is_some(), c.flat, c.delta) {
                    (true, true, true) => exec_reloc_flat_delta_wasm,
                    (true, true, false) => exec_reloc_flat_wasm,
                    (true, false, true) => exec_reloc_delta_wasm,
                    (true, false, false) => exec_reloc_wasm,
                    (false, true, true) => exec_ent_flat_delta_wasm,
                    (false, true, false) => exec_ent_flat_wasm,
                    (false, false, true) => exec_ent_delta_wasm,
                    (false, false, false) => exec_ent_wasm,
                };
                // SAFETY: as above.
                k + unsafe { exec_ent_vec(f, dst, cx, lits, c, k, n, cur, end, st) }
            }
            _ => k,
        }
    }
}

/// Checks what [`Tier::exec_ent_asm`] passes to an entry loop and can check, and returns the
/// book the loop reads: that of cx, or [`Book::EMPTY`] for blocks of type 2.
#[allow(clippy::too_many_arguments, dead_code)]
fn ent_check<'a>(
    dst: &[u8],
    cx: &Ctx<'a>,
    lits: &[u8],
    c: &Chunk,
    k: usize,
    n: usize,
    cur: [usize; 4],
    st: &[usize; 4],
) -> Book<'a> {
    let o = cx.o();
    assert!(k < n && n <= c.n_tok && c.readable() && st[1] <= lits.len());
    assert!(cur[0] <= c.n_ll && cur[1] <= c.n_off && cur[2] <= c.n_esc && cur[3] <= c.bits);
    // The loops start at position 1 or later, and with the content in place, after it.
    assert!(st[0] > 0 && st[0] >= o && st[0] - o <= dst.len());
    // The AVX-512 loops raise the offsets of flat runs to 32 without clamping them.
    assert!(!c.flat || st[0] >= MAX_LEN);
    assert!(cx.cont.is_none_or(|b| o > 0 && b.len() >= o + PAD));
    // Not checked: a repeat offset st[2] of at least 1. With 0, the loops would copy a match
    // from its own position, which exec_ent flags as one at position 0 (r == 0). Blocks start
    // with Dict::repeat, at least 1, and offsets decode to 1 or more, so it can't happen.
    let b = cx.book.unwrap_or(Book::EMPTY);
    debug_assert!(b.dir.len() == b.mask + 1 && b.buf.len() >= PAD);
    b
}

/// Runs the AVX2, NEON or wasm entry loop f on operations k to n of c, as
/// [`Tier::exec_ent_asm`] does, and returns how many it ran.
///
/// # Safety
///
/// As for [`Tier::exec_ent_asm`], with the CPU features of f's tier.
#[allow(clippy::too_many_arguments, dead_code)]
unsafe fn exec_ent_vec(
    f: EntFn,
    dst: &mut [u8],
    cx: &Ctx,
    lits: &[u8],
    c: &Chunk,
    k: usize,
    n: usize,
    cur: [usize; 4],
    end: usize,
    st: &mut [usize; 4],
) -> usize {
    let b = ent_check(dst, cx, lits, c, k, n, cur, st);
    let cont = cx.cont.unwrap_or_default();
    // SAFETY: the pointers cover their slices, which keep the memory rules: the streams are
    // checked above against c's counts, the book and the content against their padding, and
    // the counts, end, dst and lits are the caller's (see # Safety).
    unsafe {
        f(
            dst.as_mut_ptr(),
            lits.as_ptr(),
            c.tok[k..].as_ptr(),
            c.ll[cur[0]..].as_ptr(),
            c.offc[cur[1]..].as_ptr(),
            c.raw.as_ptr(),
            c.esc[cur[2]..].as_ptr(),
            n - k,
            cur[3],
            st,
            b.buf.as_ptr(),
            b.dir.as_ptr(),
            b.mask,
            end,
            cont.as_ptr(),
            cx.o(),
        )
    }
}

/// [`exec_ent_vec`] for the AVX-512 entry loops, which have no relocating variants.
///
/// # Safety
///
/// As for [`exec_ent_vec`]; the content is not in place.
#[allow(clippy::too_many_arguments, dead_code)]
unsafe fn exec_ent_raw_vec(
    f: EntRawFn,
    dst: &mut [u8],
    cx: &Ctx,
    lits: &[u8],
    c: &Chunk,
    k: usize,
    n: usize,
    cur: [usize; 4],
    end: usize,
    st: &mut [usize; 4],
) -> usize {
    let b = ent_check(dst, cx, lits, c, k, n, cur, st);
    assert!(cx.cont.is_none());
    // SAFETY: as in exec_ent_vec.
    unsafe {
        f(
            dst.as_mut_ptr(),
            lits.as_ptr(),
            c.tok[k..].as_ptr(),
            c.ll[cur[0]..].as_ptr(),
            c.offc[cur[1]..].as_ptr(),
            c.raw.as_ptr(),
            c.raw.len(),
            c.esc[cur[2]..].as_ptr(),
            n - k,
            cur[3],
            st,
            b.buf.as_ptr(),
            b.dir.as_ptr(),
            b.mask,
            end,
        )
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
/// o is its size, and the positions before o are in cont, which holds [`PAD`] bytes after them.
/// Otherwise cont is empty and o 0.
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
        v[..n].copy_from_slice(&self.cont[p..self.o]);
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

/// Runs operations k to n of c from stream positions cur, and returns where it stopped and the
/// stream positions there (Go `simdExecEnt`). It stops before an operation that starts at
/// position stop or later. It runs the chunks of blocks of type 4, with the entries of
/// `cx.book` (`SPEC_DICT.md` 2.4), and the chunks of blocks whose content `cx.cont` stays in
/// place: dst then holds the output from position `cx.base` on. Otherwise dst holds all
/// positions.
///
/// The lengths of entries are only known as they run, so it flags an operation that would end
/// past dst. Operations that start far enough from the end copy 32 bytes at a time, and entries
/// 64, from the book, which has 64 readable bytes after each entry; the others copy exactly.
/// It writes nothing past dst, and nothing before the position.
///
/// Without content, operations without output can start at position 0, and the 64-byte stores
/// of an empty entry overwrite position 0. Those at position 0 need no 0 there: their delta
/// references (r = 0) are 0, and a match there is an error.
#[allow(clippy::too_many_arguments)]
pub(super) fn exec_ent(
    dst: &mut [u8],
    cx: &Ctx,
    lits: &[u8],
    c: &Chunk,
    mut k: usize,
    n: usize,
    cur: [usize; 4],
    stop: usize,
    st: &mut [usize; 4],
) -> (usize, [usize; 4]) {
    let o = cx.o();
    let end = o + dst.len();
    let w = Win {
        dst,
        cont: cx.cont.unwrap_or_default(),
        o,
    };
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let [mut li, mut oi, mut gi, mut pos] = cur;
    while k < n && d < stop {
        let t = c.tok[k];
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
            let book = cx
                .book
                .expect("only the stats of type 4 blocks pass entry tokens");
            let nb = ml - 34;
            let (from, m) = book.entry((1 << nb) - 1 + raw_bits(c.raw, pos, nb));
            pos += nb;
            let buf = book.buf;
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
            k += 1;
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
        k += 1;
    }
    st[..3].copy_from_slice(&[d, l, last]);
    (k, [li, oi, gi, pos])
}
