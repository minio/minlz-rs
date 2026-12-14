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

//! The indexes of the entries of a phrase book that the encoders search, Go's `phraseChains` and
//! `phraseTab` (`encode_phrase.go`) and their places in `dictPhrases` (`dict.go`). They are
//! read-only, built at first use, and shared by the encoders of blocks of types 4 and 5.

use std::sync::OnceLock;

use super::Phrases;
use super::encode::Hasher;

/// The shortest entry the chains hold. The chains key entries by their first 4 bytes, and a
/// shorter entry only saves bytes between two other operations.
const MIN_ENTRY: usize = 4;

/// The most entries a walk of a chain looks at. Chains are long where many entries share their
/// first 4 bytes, as the keys of JSON do.
const CHAIN_MAX: usize = 64;

/// The shortest entry of a [`PhraseTab`], whose slots hold 6 bytes of it.
const KEY_MIN: usize = 6;

/// The indexes of a phrase book, built at first use.
#[derive(Default)]
pub(crate) struct Indexes {
    chains: OnceLock<Chains>,
    /// The slots of the tables of the fast levels by the bytes and bits of their hash, from 4
    /// and 8.
    keyed: [[OnceLock<Box<[u64]>>; 10]; 5],
}

impl Phrases {
    /// The index of Smallest and Ultra. Go's `chainIndex`.
    pub(crate) fn chains(&self) -> PhraseChains<'_> {
        PhraseChains {
            c: self.index.chains.get_or_init(|| Chains::new(self)),
            buf: self.book(),
        }
    }

    /// The table of the parsers whose match table hashes hash bytes, 4 to 8, to bits bits, 8 to
    /// 17. Go's `keyTab`.
    pub(crate) fn key_tab(&self, hash: u8, bits: u8) -> PhraseTab<'_> {
        let t = self.index.keyed[hash as usize - 4][bits as usize - 8]
            .get_or_init(|| self.new_tab(hash, bits));
        PhraseTab {
            t,
            dir: self.dir(),
            buf: self.book(),
        }
    }

    /// Each slot gets the entry of [`KEY_MIN`] bytes or more with the lowest number, so the most
    /// used, whose first bytes have its hash. Go's `newPhraseTab`.
    fn new_tab(&self, hash: u8, bits: u8) -> Box<[u64]> {
        let (mut t, h) = (vec![0u64; 1 << bits], Hasher::new(hash, bits));
        let (buf, min) = (self.book(), KEY_MIN.max(hash as usize));
        for (i, &e) in self.dir()[..self.count()].iter().enumerate() {
            if (e >> 24) as usize >= min {
                // The hash reads no bytes past the entry.
                let first = load64(buf, (e & 0xff_ffff) as usize);
                let k = &mut t[h.hash(first)];
                if *k == 0 {
                    *k = first & ((1 << 48) - 1) | ((0xffff - i) as u64) << 48;
                }
            }
        }
        t.into()
    }
}

fn load64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().expect("8 bytes"))
}

/// Reports whether the n > 8 bytes at `src[s..]` are those at `buf[off..]`, whose first 8 are
/// known to be equal: the indexes compare them first. Go's `phraseEq`.
#[inline]
fn phrase_eq(src: &[u8], s: usize, buf: &[u8], off: usize, n: usize) -> bool {
    let mut k = 8;
    while k + 8 < n {
        if load64(src, s + k) != load64(buf, off + k) {
            return false;
        }
        k += 8;
    }
    load64(src, s + n - 8) == load64(buf, off + n - 8)
}

/// The entries in chains, one for each hash of their first 4 bytes, longest first, then lowest
/// number first, so the first entry that matches is the longest and the cheapest of its length.
/// A chain is a run of `ents`, which walks read in order. Most entries that don't match differ in
/// their first 8 bytes, which `ents` holds, so walks seldom read the phrase book. Go's
/// `phraseChains`.
struct Chains {
    hasher: Hasher,
    /// The index in `ents` of the first entry of each chain, and then `ents.len()`, at most
    /// 65535.
    start: Box<[u16]>,
    ents: Box<[Link]>,
}

/// An entry in the chains: its first 8 bytes, or as many as it has, its offset in the phrase book,
/// its number, its length, and the shift that drops the bytes past the entry from a compare of 8.
/// Go's `phraseLink`.
#[derive(Clone, Copy)]
pub(crate) struct Link {
    b8: u64,
    off: u32,
    pub(crate) idx: u16,
    pub(crate) n: u8,
    shl: u8,
}

impl Link {
    /// Reports whether the first 8 bytes of the entry, or as many as it has, are those in cv.
    /// Entries of more than 8 bytes then compare the rest. Go's `starts`.
    #[inline(always)]
    fn starts(&self, cv: u64) -> bool {
        (cv ^ self.b8) << (self.shl & 63) == 0
    }
}

impl Chains {
    fn new(p: &Phrases) -> Chains {
        let (dir, buf) = (p.dir(), p.book());
        let mut order: Vec<u16> = (0..p.count() as u16)
            .filter(|&i| (dir[i as usize] >> 24) as usize >= MIN_ENTRY)
            .collect();
        let bits = (usize::BITS - order.len().leading_zeros() + 1).clamp(8, 16) as u8;
        let hasher = Hasher::new(4, bits);
        let hash = |i: u16| hasher.hash(load64(buf, (dir[i as usize] & 0xff_ffff) as usize));
        // Longest first, then lowest number first: the sort is stable.
        order.sort_by_key(|&i| (hash(i), std::cmp::Reverse(dir[i as usize] >> 24)));
        let mut start = vec![0u16; (1 << bits) + 1];
        let ents = order
            .iter()
            .map(|&i| {
                let e = dir[i as usize];
                let (off, n) = (e & 0xff_ffff, (e >> 24) as u8);
                let shl = 64 - 8 * n.min(8);
                start[hash(i) + 1] += 1;
                Link {
                    b8: load64(buf, off as usize) << shl >> shl,
                    off,
                    idx: i,
                    n,
                    shl,
                }
            })
            .collect();
        for h in 0..1 << bits {
            start[h + 1] += start[h];
        }
        Chains {
            hasher,
            start: start.into(),
            ents,
        }
    }
}

/// The index of Smallest and Ultra, with the phrase book it indexes. Go's `phraseChains`.
#[derive(Clone, Copy)]
pub(crate) struct PhraseChains<'a> {
    c: &'a Chains,
    buf: &'a [u8],
}

impl<'a> PhraseChains<'a> {
    /// Returns the entries that a walk from the 4 bytes in the low bits of cv looks at.
    #[inline]
    pub(crate) fn chain(&self, cv: u64) -> &'a [Link] {
        let h = self.c.hasher.hash(cv);
        let from = self.c.start[h] as usize;
        let to = (self.c.start[h + 1] as usize).min(from + CHAIN_MAX);
        &self.c.ents[from..to]
    }

    /// Reports whether entry e of the chain of cv, the first 8 bytes at `src[p..]`, is at
    /// `src[p..]`.
    #[inline]
    pub(crate) fn is_at(&self, e: &Link, src: &[u8], p: usize, cv: u64) -> bool {
        let n = e.n as usize;
        p + n <= src.len()
            && e.starts(cv)
            && (n <= 8 || phrase_eq(src, p, self.buf, e.off as usize, n))
    }

    /// Returns the number and length of the longest entry at `src[p..]`, of the lowest number of
    /// its length, or a length of 0. src has 8 bytes to read at p. Go's `longest`.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "the type 4 encoder of Smallest takes it")
    )]
    pub(crate) fn longest(&self, src: &[u8], p: usize) -> (usize, usize) {
        let cv = load64(src, p);
        self.chain(cv)
            .iter()
            .find(|e| self.is_at(e, src, p, cv))
            .map_or((0, 0), |e| (e.idx as usize, e.n as usize))
    }
}

/// The index of the fast levels: a slot for each hash of the match table of a parser, which the
/// parser loads next to its match candidate. The slot holds the entry of [`KEY_MIN`] bytes or
/// more with the lowest number, so the most used, whose first bytes have that hash. Go's
/// `phraseTab`.
#[derive(Clone, Copy)]
pub(crate) struct PhraseTab<'a> {
    /// The slots: the first 6 bytes of the entry, and 0xffff less its number in the top 16 bits.
    /// An empty slot, 0, has number 0xffff, which no entry has, so the directory gives it length
    /// 0.
    pub(crate) t: &'a [u64],
    dir: &'a [u32; 65536],
    buf: &'a [u8],
}

impl PhraseTab<'_> {
    /// Returns the number and length of the entry of slot v if it is at `src[s..]`, whose first 8
    /// bytes are cv, or a length of 0. src has 8 bytes to read at s.
    #[inline(always)]
    pub(crate) fn at(&self, src: &[u8], s: usize, cv: u64, v: u64) -> (usize, usize) {
        if (cv ^ v) << 16 != 0 {
            return (0, 0);
        }
        self.rest(src, s, cv, v)
    }

    /// [`PhraseTab::at`] for a slot v whose 6 bytes match.
    #[inline]
    fn rest(&self, src: &[u8], s: usize, cv: u64, v: u64) -> (usize, usize) {
        let idx = 0xffff - (v >> 48) as usize;
        let e = self.dir[idx];
        let (n, off) = ((e >> 24) as usize, (e & 0xff_ffff) as usize);
        if n < KEY_MIN
            || (cv ^ load64(self.buf, off)) << ((64 - 8 * n.min(8)) & 63) != 0
            || n > 8 && (s + n > src.len() || !phrase_eq(src, s, self.buf, off, n))
        {
            return (0, 0);
        }
        (idx, n)
    }
}

#[cfg(test)]
mod tests;
