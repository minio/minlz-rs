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

//! Blocks after the content of a dictionary, Go's `encode.go` and `encode-simd.go`: the entry
//! points of every level, as blocks and as stream chunks, of types 3 and 5 at the classic levels
//! and 2 and 4 at the SIMD levels, and the setups that make the hash tables of a block hold the
//! content. A block of type 5 without entries is one of type 3, and without content one of type
//! 0.
//!
//! The encoders take `buf`, the content followed by the block, and encode `buf[s0..]` from
//! position `s0`, the size of the content, with the repeat offset of the dictionary. The tables
//! and buffers the dictionary keeps for them live in [`DictEnc`], built at first use: master
//! tables, the content tables of setup B and the trees of Ultra's content, and pools of working
//! tables, Ultra heads and buffers, which [`Dict::set_max_idle_tables`] limits.

use std::cell::Cell;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, MutexGuard, OnceLock};

use super::{Dict, MAX_DICT_CONTENT_SIZE, MINLZ_DICT_BLOCK_TYPE, MINLZ_PHRASE_BLOCK_TYPE};
use crate::Error;
use crate::block::format::{MIN_NON_LITERAL_BLOCK_SIZE, put_uvarint_at};
use crate::block::simd::{self, MIN_SAVING};
use crate::block::{self, ENCODE_SLACK, EncodeOptions, Level, MAX_BLOCK_SIZE, Sink, UltraSnap};

/// Reports whether a block of n bytes fits in [`MAX_BLOCK_SIZE`] after content bytes of content.
fn block_fits(content: usize, n: usize) -> bool {
    n <= MAX_BLOCK_SIZE - content
}

/// Setups of the hash tables of a block with a dictionary: how they come to hold the content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Setup {
    /// Inserts the content into cleared tables for each block.
    C,
    /// Copies master tables, which the dictionary builds at first use. Ultra copies the tree of
    /// the content.
    A,
    /// Keeps tables in the state of the masters: after a block, it restores the slots of the
    /// positions the block could have written, or copies the masters when that is cheaper. Ultra
    /// copies the nodes of the tree of the content, and restores its heads after small blocks.
    F,
    /// Keeps the positions of the content in read-only tables of the dictionary, which the
    /// encoder probes next to tables of the block, cleared and sized as without a dictionary, so
    /// a block costs no table setup. SuperFast, Fastest and Balanced have it for blocks of up to
    /// [`B_LIMIT`] bytes.
    B,
}

#[cfg(test)]
thread_local! {
    /// Go's `dictSetup`: the setup of every level of the thread, if set. [`Setup::B`] applies
    /// where a level has it, and the others keep their default.
    static FORCED: Cell<Option<Setup>> = const { Cell::new(None) };
}

/// Makes the thread encode with setup s, or the default setups with `None`, until the guard
/// drops. Go's `dictSetup`, for tests.
#[cfg(test)]
pub(crate) fn force_setup(s: Option<Setup>) -> impl Drop {
    struct Restore(Option<Setup>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.set(self.0);
        }
    }
    Restore(FORCED.replace(s))
}

#[cfg(test)]
fn forced() -> Option<Setup> {
    FORCED.get()
}

#[cfg(not(test))]
fn forced() -> Option<Setup> {
    None
}

/// The largest block of setup B, whose tables have the size classes of blocks of up to 64 KiB.
const B_LIMIT: usize = 64 << 10;

/// Returns the largest block that level encodes with setup B by default, if it has setup B.
fn b_max_for(level: Level) -> Option<usize> {
    match level {
        Level::SuperFast => Some(16 << 10),
        Level::Fastest => Some(32 << 10),
        Level::Balanced => Some(16 << 10),
        Level::FastestSimd | Level::FastestSimdDelta => Some(16 << 10),
        Level::BalancedSimd | Level::BalancedSimdDelta => Some(16 << 10),
        _ => None,
    }
}

/// Returns the setup of level for a block of n bytes. Go's `dictSetupFor`.
pub(crate) fn setup_for(level: Level, n: usize) -> Setup {
    let b_max = b_max_for(level).filter(|_| n <= B_LIMIT);
    match forced() {
        Some(Setup::B) if b_max.is_some() => return Setup::B,
        Some(s) if s != Setup::B => return s,
        _ => {}
    }
    match level {
        _ if b_max.is_some_and(|m| n <= m) => Setup::B,
        Level::Ultra | Level::UltraSimd => Setup::F,
        Level::Smallest | Level::SmallestSimd if n > block::BEST_REHASH_MAX => Setup::C,
        Level::Smallest | Level::SmallestSimd => Setup::F,
        _ => Setup::A,
    }
}

/// A size class of the tables of blocks with setup B, for blocks of up to 1, 4, 16 and 64 KiB.
/// The levels have the tables and parameters of Go's assembly encoders of those classes, with
/// 32 bit entries: positions in the buffer of the content and the block.
#[derive(Clone, Copy)]
pub(crate) struct BClass {
    /// The bits of the table, or of the long and the short table of the Balanced levels.
    pub(crate) bits: [u8; 2],
    /// The number of bytes the (long) table hashes.
    pub(crate) hash: u8,
    /// The search steps from s by `(s - next_emit) >> skip_log + inc`.
    pub(crate) skip_log: u8,
    pub(crate) inc: u8,
}

/// The levels with setup B, as indexes of [`B_CLASSES`].
pub(crate) const B_SUPER_FAST: usize = 0;
pub(crate) const B_FASTEST: usize = 1;
pub(crate) const B_BALANCED: usize = 2;
pub(crate) const B_FASTEST_SIMD: usize = 3;
pub(crate) const B_BALANCED_SIMD: usize = 4;

pub(crate) const fn bc(bits: [u8; 2], hash: u8, skip_log: u8, inc: u8) -> BClass {
    BClass {
        bits,
        hash,
        skip_log,
        inc,
    }
}

/// The size classes of setup B by level and class, Go's `dictBClasses`. The last two rows are
/// FastestSimd's and BalancedSimd's.
pub(crate) const B_CLASSES: [[BClass; 4]; 5] = [
    [
        bc([9, 0], 8, 3, 4),
        bc([10, 0], 8, 4, 4),
        bc([11, 0], 8, 4, 4),
        bc([12, 0], 8, 4, 4),
    ],
    [
        bc([9, 0], 4, 4, 3),
        bc([10, 0], 4, 5, 3),
        bc([12, 0], 5, 5, 3),
        bc([13, 0], 6, 5, 3),
    ],
    [
        bc([11, 8], 6, 4, 1),
        bc([12, 10], 6, 5, 1),
        bc([14, 11], 6, 6, 1),
        bc([15, 12], 6, 6, 1),
    ],
    // The SIMD parsers step as for larger blocks. FastestSimd has the tables of Fastest: the
    // hashes of fewer bytes in smaller blocks gain more than larger tables.
    [
        bc([9, 0], 4, 6, 4),
        bc([10, 0], 4, 6, 4),
        bc([12, 0], 5, 6, 4),
        bc([13, 0], 6, 6, 4),
    ],
    [
        bc([12, 9], 7, 7, 1),
        bc([13, 11], 7, 7, 1),
        bc([15, 12], 7, 7, 1),
        bc([16, 13], 7, 7, 1),
    ],
];

/// Returns the size class of setup B of a block of n bytes.
pub(crate) fn b_class_of(n: usize) -> usize {
    match n {
        0..=1024 => 0,
        1025..=4096 => 1,
        4097..=16384 => 2,
        _ => 3,
    }
}

/// A pool of the tables of a level and class of setup B.
type BTables = Cell<Option<Box<[u32]>>>;

thread_local! {
    /// The tables of blocks of setup B by level and size class: the table, or the long table
    /// followed by the short one. Go's `dictBTables`.
    static B_TABLES: [[BTables; 4]; 5] =
        const { [const { [const { Cell::new(None) }; 4] }; 5] };
}

/// Calls enc with the cleared tables of setup B of level l and class c, and returns its result.
pub(crate) fn b_run(l: usize, c: usize, enc: impl FnOnce(&mut [u32]) -> usize) -> usize {
    let mut t = B_TABLES.with(|p| p[l][c].take()).map_or_else(
        || {
            let [l, s] = B_CLASSES[l][c].bits;
            let n = (1 << l) + if s > 0 { 1 << s } else { 0 };
            vec![0; n].into_boxed_slice()
        },
        |mut t| {
            t.fill(0);
            t
        },
    );
    let r = enc(&mut t);
    B_TABLES.with(|p| p[l][c].set(Some(t)));
    r
}

/// The bytes that the content tables of setup B hash. Every level probes the long table, and the
/// Balanced levels also the short one, where their tables of the block find no long match.
pub(crate) const B_LONG: u8 = 8;
pub(crate) const B_SHORT: u8 = 4;

/// Returns the bits of the content tables of setup B for content of n bytes: a slot for each
/// position, but at least 2^8 and at most 2^16 slots.
fn b_bits(n: usize) -> u8 {
    bit_len(n.max(2) - 1).clamp(8, 16) as u8
}

fn bit_len(x: usize) -> u32 {
    usize::BITS - x.leading_zeros()
}

/// `hash4` to `hash8` of the encoders, for hash bytes and a table of bits bits. Go's `dictHasher`.
#[derive(Clone, Copy)]
pub(crate) struct Hasher {
    shl: u32,
    shr: u32,
    prime: u64,
}

impl Hasher {
    pub(crate) const fn new(hash: u8, bits: u8) -> Hasher {
        const PRIMES: [u64; 9] = [
            0,
            0,
            0,
            0,
            2654435761,
            889523592379,
            227718039650203,
            58295818150454627,
            0xcf1bbcdcb7a56463,
        ];
        Hasher {
            shl: 64 - 8 * hash as u32,
            shr: 64 - bits as u32,
            prime: PRIMES[hash as usize],
        }
    }

    /// The hasher of t, a content table of setup B of the content hashed on hash bytes.
    pub(crate) fn of_b(t: &[u32], hash: u8) -> Hasher {
        Hasher::new(hash, t.len().trailing_zeros() as u8)
    }

    #[inline(always)]
    pub(crate) fn hash(self, u: u64) -> usize {
        ((u << self.shl).wrapping_mul(self.prime) >> self.shr) as usize
    }

    /// Hashes the 8 bytes at p in b, which must be in b.
    fn at(self, b: &[u8], p: usize) -> usize {
        self.hash(u64::from_le_bytes(b[p..p + 8].try_into().expect("8 bytes")))
    }

    /// Hashes the bytes at p in b, with zeros for those past its end, which the hashes of the
    /// encoders don't read.
    fn at_tail(self, b: &[u8], p: usize) -> usize {
        let mut v = [0; 8];
        let n = (b.len() - p).min(8);
        v[..n].copy_from_slice(&b[p..p + n]);
        self.hash(u64::from_le_bytes(v))
    }
}

/// The number of positions at the end of the content whose hashes read bytes of the block.
/// Masters leave them out, and each block inserts them.
const TAIL: usize = 7;

/// The size classes of the Go encoders, which have masters of their own: indexes of [`CLASSES`].
/// The SIMD parsers have the classes of the classic encoders, but for 64 KiB: Go's
/// `dictSIMDGo64K` and the two after it.
pub(crate) const FAST_GO_64K: usize = 0;
pub(crate) const FAST_GO: usize = 1;
pub(crate) const BLOCK_GO_64K: usize = 2;
pub(crate) const BLOCK_GO: usize = 3;
pub(crate) const BETTER_GO_64K: usize = 4;
pub(crate) const BETTER_GO: usize = 5;
pub(crate) const BEST: usize = 6;
pub(crate) const SIMD_FAST_64K: usize = 7;
pub(crate) const SIMD_BLOCK_64K: usize = 8;
pub(crate) const SIMD_BETTER_64K: usize = 9;
/// The encoders of blocks of type 5 at Fastest and Balanced with setup A: 4 classes each, for
/// content and block of up to 8M, 2M, 512K and 64K.
pub(crate) const BLOCK5_GO: usize = 10;
pub(crate) const BETTER5_GO: usize = BLOCK5_GO + 4;
const CLASS_COUNT: usize = BETTER5_GO + 4;

/// The type of the entries of the tables of a class. [`Kind::U64`] entries hold the position in
/// the low 32 bits, and the previous one in the high.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    U16,
    U32,
    U64,
}

/// The hash tables of an encoder size class. Go's `dictClass`.
struct Class {
    /// The bits and the hashed bytes of each table. A class with one table has bits 0 in `tabs[1]`.
    tabs: [(u8, u8); 2],
    kind: Kind,
    /// The largest block whose slots setup F restores one by one. Larger blocks copy the masters.
    replay_max: usize,
}

const fn class(kind: Kind, tabs: [(u8, u8); 2]) -> Class {
    let size = match kind {
        Kind::U16 => 2,
        Kind::U32 => 4,
        Kind::U64 => 8,
    };
    let mut bytes = size << tabs[0].0;
    if tabs[1].0 > 0 {
        bytes += size << tabs[1].0;
    }
    // A restored slot costs about as much as copying 64 bytes.
    Class {
        tabs,
        kind,
        replay_max: bytes / 64,
    }
}

/// The tables of the encoders in `block/encode_l0.rs` to `encode_l3.rs` and of the SIMD parsers
/// in `block/simd/parse_*.rs`. Go's `dictClasses`.
const CLASSES: [Class; CLASS_COUNT] = [
    class(Kind::U16, [(12, 8), (0, 0)]),
    class(Kind::U32, [(13, 8), (0, 0)]),
    class(Kind::U16, [(13, 5), (0, 0)]),
    class(Kind::U32, [(15, 6), (0, 0)]),
    class(Kind::U16, [(15, 6), (12, 4)]),
    class(Kind::U32, [(17, 7), (14, 4)]),
    Class {
        replay_max: block::BEST_REHASH_MAX,
        ..class(Kind::U64, [(20, 8), (18, 4)])
    },
    class(Kind::U16, [(13, 8), (0, 0)]),
    class(Kind::U16, [(14, 6), (0, 0)]),
    class(Kind::U16, [(16, 7), (13, 4)]),
    // The type 5 encoders have the tables of Go's assembly encoders without a dictionary, in 32
    // bit entries.
    class(Kind::U32, [(15, 6), (0, 0)]),
    class(Kind::U32, [(15, 6), (0, 0)]),
    class(Kind::U32, [(14, 6), (0, 0)]),
    class(Kind::U32, [(13, 6), (0, 0)]),
    class(Kind::U32, [(17, 7), (14, 4)]),
    class(Kind::U32, [(17, 7), (14, 4)]),
    class(Kind::U32, [(16, 7), (13, 4)]),
    class(Kind::U32, [(15, 6), (12, 4)]),
];

/// The hash tables of a size class, as typed tables of an encoder. Go's `dictWork`.
pub(crate) struct Work {
    u16: [Box<[u16]>; 2],
    u32: [Box<[u32]>; 2],
    u64: [Box<[u64]>; 2],
}

/// Returns t as an array, which it must be the size of.
fn arr<E, const N: usize>(t: &mut [E]) -> &mut [E; N] {
    t.try_into().expect("a table of the class")
}

impl Work {
    /// Returns zeroed tables of class c.
    fn alloc(c: &Class) -> Work {
        let mut w = Work {
            u16: Default::default(),
            u32: Default::default(),
            u64: Default::default(),
        };
        for (i, &(bits, _)) in c.tabs.iter().enumerate() {
            if bits == 0 {
                break;
            }
            let n = 1 << bits;
            match c.kind {
                Kind::U16 => w.u16[i] = vec![0; n].into(),
                Kind::U32 => w.u32[i] = vec![0; n].into(),
                Kind::U64 => w.u64[i] = vec![0; n].into(),
            }
        }
        w
    }

    /// Holds the tables l and s of a class of 64 bit entries.
    pub(crate) fn of_u64<const L: usize, const S: usize>(
        l: Box<[u64; L]>,
        s: Box<[u64; S]>,
    ) -> Work {
        Work {
            u16: Default::default(),
            u32: Default::default(),
            u64: [l, s],
        }
    }

    /// Returns the tables of [`Work::of_u64`].
    pub(crate) fn into_u64<const L: usize, const S: usize>(self) -> (Box<[u64; L]>, Box<[u64; S]>) {
        let [l, s] = self.u64;
        match (l.try_into(), s.try_into()) {
            (Ok(l), Ok(s)) => (l, s),
            _ => unreachable!("tables of Work::of_u64"),
        }
    }

    fn load(&mut self, m: &Work) {
        for i in 0..2 {
            self.u16[i].copy_from_slice(&m.u16[i]);
            self.u32[i].copy_from_slice(&m.u32[i]);
            self.u64[i].copy_from_slice(&m.u64[i]);
        }
    }

    fn clear(&mut self) {
        for i in 0..2 {
            self.u16[i].fill(0);
            self.u32[i].fill(0);
            self.u64[i].fill(0);
        }
    }

    /// The table of a class with one table of 16 bit entries.
    pub(crate) fn u16<const N: usize>(&mut self) -> &mut [u16; N] {
        arr(&mut self.u16[0])
    }

    pub(crate) fn u32<const N: usize>(&mut self) -> &mut [u32; N] {
        arr(&mut self.u32[0])
    }

    /// The long and the short table of a class with two tables of 16 bit entries.
    pub(crate) fn u16x2<const L: usize, const S: usize>(
        &mut self,
    ) -> (&mut [u16; L], &mut [u16; S]) {
        let [l, s] = &mut self.u16;
        (arr(l), arr(s))
    }

    /// The tables of a class of 32 bit entries; the second is empty for a class with one table.
    pub(crate) fn u32s(&mut self) -> (&mut [u32], &mut [u32]) {
        let [l, s] = &mut self.u32;
        (l, s)
    }

    pub(crate) fn u32x2<const L: usize, const S: usize>(
        &mut self,
    ) -> (&mut [u32; L], &mut [u32; S]) {
        let [l, s] = &mut self.u32;
        (arr(l), arr(s))
    }

    pub(crate) fn u64x2<const L: usize, const S: usize>(
        &mut self,
    ) -> (&mut [u64; L], &mut [u64; S]) {
        let [l, s] = &mut self.u64;
        (arr(l), arr(s))
    }
}

impl Class {
    /// Writes the positions from to to of buf to the tables of w, as the encoders do.
    fn insert(&self, w: &mut Work, buf: &[u8], from: usize, to: usize) {
        for (i, &(bits, hash)) in self.tabs.iter().enumerate() {
            if bits == 0 {
                break;
            }
            let h = Hasher::new(hash, bits);
            match self.kind {
                Kind::U16 => (from..to).for_each(|p| w.u16[i][h.at(buf, p)] = p as u16),
                Kind::U32 => (from..to).for_each(|p| w.u32[i][h.at(buf, p)] = p as u32),
                Kind::U64 => {
                    let t = &mut w.u64[i];
                    for p in from..to {
                        let x = h.at(buf, p);
                        t[x] = p as u64 | t[x] << 32;
                    }
                }
            }
        }
    }

    /// Copies the slots of the positions from to to of buf from m to w.
    fn restore(&self, w: &mut Work, m: &Work, buf: &[u8], from: usize, to: usize) {
        for (i, &(bits, hash)) in self.tabs.iter().enumerate() {
            if bits == 0 {
                break;
            }
            let h = Hasher::new(hash, bits);
            match self.kind {
                Kind::U16 => restore(&mut w.u16[i], &m.u16[i], buf, from, to, h),
                Kind::U32 => restore(&mut w.u32[i], &m.u32[i], buf, from, to, h),
                Kind::U64 => restore(&mut w.u64[i], &m.u64[i], buf, from, to, h),
            }
        }
    }
}

fn restore<E: Copy>(t: &mut [E], m: &[E], buf: &[u8], from: usize, to: usize, h: Hasher) {
    for p in from..to {
        let x = h.at_tail(buf, p);
        t[x] = m[x];
    }
}

/// The hash tables of a dictionary for one size class of an encoder. Go's `dictTabs`.
#[derive(Default)]
struct Tabs {
    master: OnceLock<Work>,
    /// Working tables for setups A and C.
    work: Mutex<Vec<Work>>,
    /// Working tables for setup F, in the state of the master.
    clean: Mutex<Vec<Work>>,
}

/// The encoder state of a dictionary, built at first use. Go's `dictEnc`.
pub(crate) struct DictEnc {
    /// Buffers of the content followed by a block.
    bufs: Mutex<Vec<Vec<u8>>>,
    /// The content tables of setup B, short and long.
    b_tabs: [OnceLock<Box<[u32]>>; 2],
    tabs: [Tabs; CLASS_COUNT],
    /// The trees of Ultra by their bits of heads.
    ultra: [OnceLock<UltraSnap>; 21],
}

impl DictEnc {
    pub(crate) fn new() -> DictEnc {
        DictEnc {
            bufs: Mutex::default(),
            b_tabs: Default::default(),
            tabs: Default::default(),
            ultra: std::array::from_fn(|_| OnceLock::new()),
        }
    }
}

/// Locks a pool. A panic while it was locked leaves its tables intact.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The idle entries each pool of a dictionary keeps by default: one per thread that can run at
/// once, so encodes on every core reuse their tables. Go's garbage collector empties idle pools;
/// Rust has none, so a pool keeps what it holds until the dictionary is dropped or its limit is
/// lowered.
pub(super) fn default_keep() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Returns v to pool, unless it already holds keep entries.
pub(crate) fn pool_put<T>(pool: &Mutex<Vec<T>>, v: T, keep: &AtomicUsize) {
    let mut p = lock(pool);
    if p.len() < keep.load(Relaxed) {
        p.push(v);
    }
}

/// Drops the entries of pool beyond keep.
fn pool_trim<T>(pool: &Mutex<Vec<T>>, keep: usize) {
    lock(pool).truncate(keep);
}

/// A buffer of a dictionary's pool: the content followed by a block. It goes back on drop.
struct BlockBuf<'a> {
    pool: &'a Mutex<Vec<Vec<u8>>>,
    keep: &'a AtomicUsize,
    buf: Vec<u8>,
}

impl std::ops::Deref for BlockBuf<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.buf
    }
}

impl Drop for BlockBuf<'_> {
    fn drop(&mut self) {
        // Buffers of blocks over 1 MiB aren't kept, as Ultra's parsers aren't.
        if self.buf.capacity() <= MAX_DICT_CONTENT_SIZE + (1 << 20) {
            pool_put(self.pool, std::mem::take(&mut self.buf), self.keep);
        }
    }
}

impl Dict {
    fn encoder(&self) -> &DictEnc {
        self.inner.enc.get_or_init(|| Box::new(DictEnc::new()))
    }

    /// Reports whether blocks at level take entries of the phrase book, as blocks of type 5 or 4:
    /// every level but SuperFast, if the dictionary has a phrase book. Go's `usesPhrases`.
    pub(crate) fn uses_phrases(&self, level: Level) -> bool {
        self.phrases().is_some() && level != Level::SuperFast
    }

    /// Sets how many idle copies the dictionary keeps between encodes in each of its pools: of
    /// the working hash tables of each encoder and size class, of the heads of the Ultra levels'
    /// trees, and of the buffers that hold the content followed by a block. The default is the
    /// number of threads that can run at once ([`std::thread::available_parallelism`]), so
    /// encodes on every core reuse them.
    ///
    /// Each encode that runs at the same time as others with the dictionary takes its own copies:
    /// of the tables, 10 MiB at the Smallest levels and up to 576 KiB at the others; of the heads,
    /// up to 1 MiB at the Ultra levels, for blocks of up to 4 KiB; and a buffer of the content and
    /// the block, which is kept for blocks of up to 1 MiB. An encode that finds no idle copy makes
    /// one, the tables from the dictionary's master tables, which costs about as much as copying
    /// them. A lower limit bounds the memory a dictionary keeps after a burst of concurrent
    /// encodes, at the cost of those copies. Lowering it frees the copies above it at once. It
    /// applies to every clone of the dictionary, and builds nothing for a dictionary that has not
    /// encoded yet.
    pub fn set_max_idle_tables(&self, n: usize) {
        self.inner.keep.store(n, Relaxed);
        let Some(enc) = self.inner.enc.get() else {
            return;
        };
        pool_trim(&enc.bufs, n);
        for t in &enc.tabs {
            pool_trim(&t.work, n);
            pool_trim(&t.clean, n);
        }
        for s in enc.ultra.iter().filter_map(OnceLock::get) {
            s.trim(n);
        }
    }

    /// Returns a buffer from the pool of the dictionary with the content followed by src.
    fn block_buf(&self, src: &[u8]) -> BlockBuf<'_> {
        let enc = self.encoder();
        let (pool, keep) = (&enc.bufs, &*self.inner.keep);
        let content = self.content().bytes();
        let need = content.len() + src.len();
        // The content is copied once per buffer.
        let mut buf = lock(pool)
            .pop()
            .filter(|b| b.capacity() >= need)
            .unwrap_or_else(|| {
                let mut b = Vec::with_capacity(need);
                b.extend_from_slice(content);
                b
            });
        buf.truncate(content.len());
        buf.extend_from_slice(src);
        BlockBuf { pool, keep, buf }
    }

    /// Returns the content table of setup B of the content hashed on hash bytes, [`B_LONG`] or
    /// [`B_SHORT`]. It has `1 << b_bits(content size)` entries, each with the last position of
    /// its hash.
    pub(crate) fn b_content(&self, hash: u8) -> &[u32] {
        self.encoder().b_tabs[(hash / B_LONG) as usize].get_or_init(|| {
            let c = self.content();
            let n = c.bytes().len();
            let bits = b_bits(n);
            let mut t = vec![0; 1 << bits].into_boxed_slice();
            let h = Hasher::new(hash, bits);
            // Each position hashes bytes of the content only. The loads reach into the padding.
            let c = c.padded();
            for p in 0..(n + 1).saturating_sub(hash as usize) {
                t[h.at(c, p)] = p as u32;
            }
            t
        })
    }

    /// Calls enc with tables of class c that hold the content before s0 in buf, as setup says,
    /// and returns its result. Go's `dictRun`.
    pub(crate) fn dict_run(
        &self,
        c: usize,
        setup: Setup,
        buf: &[u8],
        s0: usize,
        enc: impl FnOnce(&mut Work) -> usize,
    ) -> usize {
        let (t, cl) = (&self.encoder().tabs[c], &CLASSES[c]);
        let pool = if setup == Setup::F { &t.clean } else { &t.work };
        let w = lock(pool).pop();
        let zero = w.is_none();
        let mut w = w.unwrap_or_else(|| Work::alloc(cl));
        self.dict_prepare(c, setup, &mut w, zero, buf, s0);
        let r = enc(&mut w);
        if setup == Setup::F {
            if buf.len() - s0 <= cl.replay_max {
                // Blocks write positions up to 4 bytes before their end, hashed with loads of 8
                // bytes.
                cl.restore(
                    &mut w,
                    self.dict_master(c),
                    buf,
                    s0.saturating_sub(TAIL),
                    buf.len() - 3,
                );
            } else {
                w.load(self.dict_master(c));
            }
        }
        pool_put(pool, w, &self.inner.keep);
        r
    }

    /// Makes the tables w of class c hold the content before s0 in buf, as setup says. zero
    /// tells that w is zeroed. Otherwise it is in the state that setup leaves. Go's
    /// `dictPrepare`.
    pub(crate) fn dict_prepare(
        &self,
        c: usize,
        setup: Setup,
        w: &mut Work,
        zero: bool,
        buf: &[u8],
        s0: usize,
    ) {
        let cl = &CLASSES[c];
        match setup {
            Setup::C => {
                if !zero {
                    w.clear();
                }
                cl.insert(w, buf, 0, s0.saturating_sub(TAIL));
            }
            // Encoders without setup B use A.
            Setup::A | Setup::B => w.load(self.dict_master(c)),
            Setup::F if zero => w.load(self.dict_master(c)),
            Setup::F => {}
        }
        cl.insert(w, buf, s0.saturating_sub(TAIL), s0);
    }

    /// Returns the master tables of class c: the positions of the content that hash only its
    /// bytes.
    fn dict_master(&self, c: usize) -> &Work {
        self.encoder().tabs[c].master.get_or_init(|| {
            let mut m = Work::alloc(&CLASSES[c]);
            let content = self.content().bytes();
            CLASSES[c].insert(&mut m, content, 0, content.len().saturating_sub(TAIL));
            m
        })
    }

    /// Returns the tree of the content for a block after it in buf at level, or `None` with
    /// setup C, which inserts the content into the tree for each block. It also reports whether
    /// the block borrows the heads instead of copying them: with setup F, when restoring the
    /// heads of its positions costs less than copying all, which a block of n positions does up
    /// to about 1/64 of the heads. Go's `ultraSnap`.
    pub(crate) fn ultra_snap(&self, level: Level, buf: &[u8]) -> (Option<&UltraSnap>, bool) {
        let n = buf.len() - self.content_size();
        let setup = setup_for(level, n);
        if setup == Setup::C {
            return (None, false);
        }
        let bits = block::ultra_hash_bits(buf.len());
        let s = self.encoder().ultra[bits as usize]
            .get_or_init(|| UltraSnap::new(self.content().bytes(), bits, self.inner.keep.clone()));
        (Some(s), setup == Setup::F && n <= 1 << bits >> 6)
    }
}

/// Encodes src as a block with the dictionary d at a classic level, appending to dst. Blocks are
/// encoded after the content, as type 5 at levels that take entries of the phrase book, otherwise
/// as type 3. A block of type 5 without entries is one of type 3, and without content one of type
/// 0. Blocks are stored as type 0 when that isn't smaller. Go's `encodeMinLZ`.
pub(crate) fn encode_minlz(
    d: &Dict,
    dst: &mut Vec<u8>,
    src: &[u8],
    level: Level,
) -> Result<(), Error> {
    encode_minlz_sink::<()>(d, dst, src, level)
}

/// [`encode_minlz`], which gives S what the encoders do (see [`Sink`]). Go's `encodeMinLZ` with
/// a sink, whose plain encoders are those that [`block::append_encoded`] takes.
pub(crate) fn encode_minlz_sink<S: Sink>(
    d: &Dict,
    dst: &mut Vec<u8>,
    src: &[u8],
    level: Level,
) -> Result<(), Error> {
    let (n, s0) = (src.len(), d.content_size());
    if !block_fits(s0, n) {
        return Err(Error::TooLarge);
    }
    let phrases = d.uses_phrases(level);
    if s0 == 0 && !phrases || n < MIN_NON_LITERAL_BLOCK_SIZE {
        return block::append_encoded(dst, src, level);
    }
    let buf = d.block_buf(src);
    // The indicator byte, the header of 4 bytes, and the room of the encoders: the block plus
    // 2 + ENCODE_SLACK bytes, as without a dictionary. Go's dictSmallBlock rule gives its encoders
    // their room in small blocks.
    let start = dst.len();
    let room = 5 + n + 2 + ENCODE_SLACK;
    block::reserve_room(dst, room);
    dst.resize(start + room, 0);
    let m = encode_minlz_block::<S>(d, &mut dst[start + 1..], &buf, level);
    if m == 0 || 1 + m >= n + 2 {
        dst.truncate(start);
        block::encode_uncompressed(dst, src);
    } else {
        dst[start] = 0;
        dst.truncate(start + 1 + m);
    }
    Ok(())
}

/// Encodes the block after the content of d in buf at a classic level as the body of a stream
/// chunk at `dst[start..]`, its header varint and a block of type 0, 3 or 5, as stream writers
/// keep the content in front of their blocks. It returns the size, 0 if that isn't smaller than
/// the block, or None for blocks that the plain encoders write: without content or entries, and
/// below [`MIN_NON_LITERAL_BLOCK_SIZE`]. `dst` grows as needed and keeps its length.
pub(crate) fn encode_minlz_chunk(
    d: &Dict,
    dst: &mut Vec<u8>,
    start: usize,
    buf: &[u8],
    level: Level,
) -> Option<usize> {
    let (s0, n) = (d.content_size(), buf.len() - d.content_size());
    if s0 == 0 && !d.uses_phrases(level) || n < MIN_NON_LITERAL_BLOCK_SIZE {
        return None;
    }
    let end = start + 4 + n + 2 + ENCODE_SLACK;
    if dst.len() < end {
        dst.resize(end, 0);
    }
    let m = encode_minlz_block::<()>(d, &mut dst[start..end], buf, level);
    Some(if m < n { m } else { 0 })
}

/// Encodes buf, the content of d followed by a block, at a classic level to dst as a block from
/// its header varint, and returns its size, or 0 if the encoder gives up. Go's
/// `encodeMinLZBlock`.
fn encode_minlz_block<S: Sink>(d: &Dict, dst: &mut [u8], buf: &[u8], level: Level) -> usize {
    let s0 = d.content_size();
    let n = buf.len() - s0;
    if n < MIN_NON_LITERAL_BLOCK_SIZE {
        return 0;
    }
    let (m, ents) = block::encode_dict_block::<S>(&mut dst[4..], buf, d, level);
    let typ = if m == 0 {
        return 0;
    } else if ents {
        MINLZ_PHRASE_BLOCK_TYPE
    } else if s0 > 0 {
        MINLZ_DICT_BLOCK_TYPE
    } else {
        // Without entries or content, a block of type 5 is one of type 0.
        let h = put_uvarint_at(dst, n as u64);
        dst.copy_within(4..4 + m, h);
        return h + m;
    };
    // The header of types 3 and 5 has 4 bytes, as 3<<24 has 26 bits.
    put_uvarint_at(dst, (typ as u64) << 24 | n as u64);
    4 + m
}

/// Encodes src as a block with the dictionary d at a SIMD level, appending to dst: of type 4 if it
/// copies entries of the phrase book of d, which every SIMD level looks for, else of type 2, also
/// without content, as the block may select dictionary tables, or stored as type 0 when that isn't
/// smaller. opts are the options of the block, which must be in range. Go's `(d *Dict) encodeSIMD`.
pub(crate) fn encode_simd(
    d: &Dict,
    dst: &mut Vec<u8>,
    src: &[u8],
    level: Level,
    opts: &EncodeOptions,
) -> Result<(), Error> {
    encode_simd_sink::<()>(d, dst, src, level, opts)
}

/// [`encode_simd`], which gives S what the encoder does (see [`Sink`]). Go's `encodeSIMDSink`.
pub(crate) fn encode_simd_sink<S: Sink>(
    d: &Dict,
    dst: &mut Vec<u8>,
    src: &[u8],
    level: Level,
    opts: &EncodeOptions,
) -> Result<(), Error> {
    let (n, s0) = (src.len(), d.content_size());
    if !block_fits(s0, n) {
        return Err(Error::TooLarge);
    }
    // No SIMD block saves enough of so few bytes, so they don't build the tables of d.
    if n <= MIN_SAVING {
        block::encode_uncompressed(dst, src);
        return Ok(());
    }
    let b;
    let buf = if s0 > 0 {
        b = d.block_buf(src);
        &b[..]
    } else {
        src
    };
    // The indicator byte and the room of the encoder, as without a dictionary.
    let max = block::max_encoded_len(n).ok_or(Error::TooLarge)?;
    let start = dst.len();
    block::reserve_room(dst, max);
    dst.resize(start + max, 0);
    let m =
        simd::encode_block_simd_dict::<S>(&mut dst[start + 1..], buf, level.into(), Some(d), opts);
    if m == 0 {
        dst.truncate(start);
        block::encode_uncompressed(dst, src);
    } else {
        dst[start] = 0;
        dst.truncate(start + 1 + m);
    }
    Ok(())
}

/// Encodes the block after the content of d in buf at a SIMD level as the body of a stream chunk
/// at `dst[start..]`, a block of type 2 or 4, as stream writers keep the content in front of their
/// blocks. It returns the size, or 0 if the block doesn't compress. `dst` grows as needed and
/// keeps its length. opts are the options of the block, which must be in range. The SIMD part of
/// Go's `(w *Writer) encodeBlock` with a dictionary.
pub(crate) fn encode_simd_chunk(
    d: &Dict,
    dst: &mut Vec<u8>,
    start: usize,
    buf: &[u8],
    level: Level,
    opts: &EncodeOptions,
) -> Result<usize, Error> {
    let n = buf.len() - d.content_size();
    // No SIMD block is this small.
    if n <= MIN_SAVING {
        return Ok(0);
    }
    let end = start + block::max_encoded_len(n).ok_or(Error::TooLarge)?;
    if dst.len() < end {
        dst.resize(end, 0);
    }
    let m =
        simd::encode_block_simd_dict::<()>(&mut dst[start..end], buf, level.into(), Some(d), opts);
    Ok(if m < n { m } else { 0 })
}

#[cfg(test)]
mod phrase_tests;
#[cfg(test)]
mod simd_phrase_tests;
#[cfg(test)]
mod tests;
