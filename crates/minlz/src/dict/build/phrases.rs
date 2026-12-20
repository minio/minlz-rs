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

//! The builder of phrase books (`SPEC_DICT.md` 1.4), Go's `dict_build_phrases.go`.
//!
//! [`PhraseBuilder::book`] fits a phrase book to a level and a content. It collects candidate
//! entries once for all levels: it encodes the training blocks after the training data before them
//! as a dictionary, and takes the strings that they copy from it, cut into pieces of 4-64 bytes,
//! that it sees at least twice. It then encodes the training blocks with the candidates at the
//! level, and keeps the entries that they use, most used first. From effort 2, pass 2 orders them
//! again by their uses in all the training input. [`PhraseBuilder::finish`] trims them as the
//! options say. Every choice is made with the encoders of the level, which report the copies and
//! the entries they write ([`Record`]).
//!
//! The same input and options give the same phrase book, whatever the number of workers.

use std::cell::OnceCell;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::io;

use super::{
    Blocks, DictBuilder, Record, assemble, each, encode, encode_all, encode_rec, parallel, samples,
    store_smallest,
};
use crate::block::{self, Level};
use crate::dict::encode::Hasher;
use crate::dict::{Dict, MAX_DICT_CONTENT_SIZE, MAX_ENTRY};
use crate::pcg::Pcg;
use crate::{Error, xxh3};

/// The most entries of a phrase book (`SPEC_DICT.md` 1.4).
pub(super) const MAX_ENTRIES: usize = 65535;
/// The shortest entry the builder takes (Go `phraseMinEntry`).
const MIN_ENTRY: usize = 4;
/// The shortest entry that the phrase tables of the fast levels hold without a short table (Go
/// `phraseKeyMin`).
const KEY_MIN: usize = 6;

// Candidates come from units of the training blocks: blocks of BIG_BLOCK bytes or more are cut
// into units of UNIT, and smaller blocks are units as they are. Units are encoded in groups of
// GROUP or more after up to HISTORY bytes of the units before them. In Go, groups of 4 MiB gave
// 0.5-4.3% smaller test blocks than groups of 16 KiB on records, logs, JSON and CSV at every
// classic level; groups of 256 KiB to 2 MiB gave less, and 7 MiB no more.
const UNIT: usize = 16 << 10;
const BIG_BLOCK: usize = 64 << 10;
const GROUP: usize = 4 << 20;
const HISTORY: usize = MAX_DICT_CONTENT_SIZE;

/// The most entries of each slot of a phrase table that refinement tries (Go `phraseSlotRounds`).
const SLOT_ROUNDS: usize = 3;

/// Entries of a phrase book and their uses.
pub(super) type Book<'e> = (Vec<&'e [u8]>, Vec<u64>);

/// The settings of an effort (Go `phraseEfforts`).
struct Effort {
    /// The most bytes of training blocks that candidates are collected from and that refinement
    /// encodes.
    budget: u64,
    /// The levels whose blocks give the candidates, the same for every level.
    collectors: [Level; 2],
    /// The most rounds of refinement.
    rounds: usize,
}

/// The efforts 1, 2 and 3; pass 2 follows from effort 2. In Go, candidates from 64 MiB of streams
/// of 1 MiB blocks made the test samples 0.6-1.3% smaller than from 16 MiB at Balanced, Smallest
/// and their SIMD levels, and candidates from all 192 MiB of training samples 0.8-1.8%.
const EFFORTS: [Effort; 3] = [
    Effort {
        budget: 16 << 20,
        collectors: [Level::Balanced, Level::Smallest],
        rounds: 2,
    },
    Effort {
        budget: 64 << 20,
        collectors: [Level::Balanced, Level::Smallest],
        rounds: 2,
    },
    // Occ keeps positions in 32 bits.
    Effort {
        budget: u32::MAX as u64,
        collectors: [Level::Balanced, Level::Smallest],
        rounds: 2,
    },
];

/// Builds phrase books for dictionaries of training blocks, and tests its choices on test blocks,
/// which it doesn't build from (Go `phraseBuilder`).
///
/// The entries are trimmed after refinement, or pass 2: to those that a share or a size limit
/// keeps, and otherwise to those that the training blocks use at least 1, 2 or 4 times, times how
/// many more bytes pass 2 counted, and with more also 1, whichever compresses the test blocks
/// best; or to none, the content alone, if that compresses them best. The fast levels take the
/// fewest entries within 0.5% of the best, and none unless the entries save 0.3-3% against the
/// content alone (see [`tolerance`]).
pub(super) struct PhraseBuilder<'a> {
    /// The most entries, the least share of their uses in the test blocks in millionths, and the
    /// most bytes that a phrase book takes in a dictionary, with the varint of its size. 0 drops
    /// none and sets no limit.
    entries: usize,
    share: u64,
    size: usize,
    workers: usize,
    collectors: [Level; 2],
    rounds: usize,
    /// The training blocks spread evenly up to the budget of the effort.
    pub(super) train: Vec<&'a [u8]>,
    /// The test blocks.
    pub(super) test: Blocks<'a>,
    /// The size of the largest blocks, which refine_keyed fits the phrase tables to.
    block: usize,
    /// Adds the entries that Smallest uses to the phrase books of the levels with phrase tables.
    any_level: bool,
    /// Counts the bytes that the content and the phrase book take in a dictionary in each choice
    /// ([`PhraseBuilder::stored`]).
    whole: bool,
    /// The candidates, collected at the first build that needs them.
    cands: OnceCell<Vec<Vec<u8>>>,
}

impl<'a> PhraseBuilder<'a> {
    /// Returns a builder of phrase books fitted to the training blocks train, of up to block
    /// bytes, which tests its choices on the blocks test, with the options of b.
    pub(super) fn new(
        b: &DictBuilder,
        workers: usize,
        train: &[&'a [u8]],
        test: Blocks<'a>,
        block: usize,
    ) -> Self {
        let e = &EFFORTS[b.effort - 1];
        PhraseBuilder {
            entries: b.phrases,
            share: (b.phrase_share * 1e6).round() as u64,
            size: b.phrase_size,
            workers,
            collectors: e.collectors,
            rounds: e.rounds,
            train: samples::spread(train, e.budget),
            test,
            block,
            any_level: b.phrases_any,
            whole: b.whole,
            cands: OnceCell::new(),
        }
    }

    /// Returns the candidates that the training blocks use at level with content, most used first,
    /// and their uses, or none if the options or the level want no phrase book. With any_level, at
    /// a level with phrase tables, it also returns the candidates that Smallest uses, most used
    /// first, for [`PhraseBuilder::finish`] (Go `start`, but for the sizes of the test blocks).
    pub(super) fn book(&self, content: &[u8], level: Level) -> io::Result<(Book<'_>, Vec<&[u8]>)> {
        if self.entries == 0 || !uses_entries(level)? {
            return Ok(Default::default());
        }
        let cands = self.candidates()?;
        let refs: Vec<&[u8]> = cands.iter().map(|c| &c[..]).collect();
        let book = self.refine_level(content, &refs, level)?;
        if !self.any_level || keys(level, self.block, content.len()).is_none() {
            return Ok((book, Vec::new()));
        }
        let all = self.uses(&Blocks::Mem(&self.train), Level::Smallest, content, &refs)?;
        Ok((book, by_uses(&refs, &all).0))
    }

    /// Returns a dictionary of content with a phrase book of the entries of ents, ordered by their
    /// uses, that the options keep (see [`PhraseBuilder::trim`]), or of content alone if none is
    /// kept. The entries of others that those leave out follow, in order, as many as the limits on
    /// entries and size allow. Its content and phrase book are each stored in the smallest block
    /// of several (`SPEC_DICT.md` 1.6), so unlike [`Dict::from_content`], the same content can get
    /// another ID. It returns the dictionary and the bytes that the content and the phrase book
    /// take in it. content_size is the size of the test blocks with the content alone (Go
    /// `finish`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        &self,
        content: &[u8],
        ents: &[&[u8]],
        uses: &[u64],
        others: &[&[u8]],
        level: Level,
        scale: u64,
        content_size: u64,
    ) -> io::Result<(Dict, usize, usize)> {
        let ents = if ents.is_empty() {
            Vec::new()
        } else {
            self.trim(content, ents, uses, others, level, content_size, scale)?
        };
        let own = ents.len();
        let ents = self.with_others(&ents, others, level);
        let book = (!ents.is_empty()).then(|| section(&layout(&ents, level, own), store_smallest));
        let stored = store_smallest(content);
        let d = super::super::parse(assemble(&stored, book.as_deref()).into())?;
        Ok((d, stored.len(), book.map_or(0, |b| b.len())))
    }

    /// Returns ents followed by the entries of others that ents leaves out, in order, as many as
    /// the limits on entries and size allow (Go `withOthers`).
    fn with_others<'e>(
        &self,
        ents: &[&'e [u8]],
        others: &[&'e [u8]],
        level: Level,
    ) -> Vec<&'e [u8]> {
        let mut ents = ents.to_vec();
        if others.is_empty() {
            return ents;
        }
        let own = ents.len();
        let have: HashSet<&[u8]> = ents.iter().copied().collect();
        for &e in others {
            if ents.len() == self.entries {
                break;
            }
            if !have.contains(e) {
                ents.push(e);
            }
        }
        if self.size > 0 {
            // trim kept the level's entries within the size. The others are added by bisection,
            // as by_size does, probing as Go's sort.Search does.
            let over = |m: usize| {
                section(&layout(&ents[..own + m + 1], level, own), store_small).len() > self.size
            };
            let (mut lo, mut hi) = (0, ents.len() - own);
            while lo < hi {
                let m = (lo + hi) / 2;
                if over(m) {
                    hi = m;
                } else {
                    lo = m + 1;
                }
            }
            ents.truncate(own + lo);
        }
        ents
    }

    /// Returns the bytes that content and a phrase book of ents, with the entries of others that
    /// finish adds, take in a dictionary for level, as finish stores them, if the builder counts
    /// them in its choices, else 0. Without whole_input, the dictionary is for other data too,
    /// which pays for it (Go `stored`).
    pub(super) fn stored(
        &self,
        content: &[u8],
        ents: &[&[u8]],
        others: &[&[u8]],
        level: Level,
    ) -> u64 {
        if !self.whole {
            return 0;
        }
        let all = self.with_others(ents, others, level);
        let book = if all.is_empty() {
            0
        } else {
            section(&layout(&all, level, ents.len()), store_smallest).len()
        };
        (store_smallest(content).len() + book) as u64
    }

    /// Returns the candidates, which it collects at the first call (Go `candidates`).
    fn candidates(&self) -> io::Result<&[Vec<u8>]> {
        if let Some(c) = self.cands.get() {
            return Ok(c);
        }
        let c = self.collect()?;
        Ok(self.cands.get_or_init(|| c))
    }

    /// Encodes blocks at level with a dictionary of content and a phrase book of ents, and returns
    /// the uses of each entry. Stored blocks use none (Go `uses`).
    pub(super) fn uses(
        &self,
        blocks: &Blocks<'_>,
        level: Level,
        content: &[u8],
        ents: &[&[u8]],
    ) -> io::Result<Vec<u64>> {
        let d = temp(content, ents)?;
        let mut uses = vec![0; ents.len()];
        each(
            self.workers,
            blocks,
            || (Vec::new(), Record::default(), Vec::<u64>::new()),
            |(blk, rec, counts), _, src| {
                encode_rec(Some(&d), blk, src, level, rec)?;
                // A stored block copies no entries, whatever the encoder tried.
                if stored(blk) {
                    return Ok(());
                }
                if counts.is_empty() {
                    counts.resize(ents.len(), 0);
                }
                for &e in &rec.ents {
                    counts[e as usize] += 1;
                }
                Ok(())
            },
            |states| {
                for (_, _, c) in &states {
                    for (u, n) in uses.iter_mut().zip(c) {
                        *u += n;
                    }
                }
            },
        )?;
        Ok(uses)
    }

    /// Encodes the training blocks at level with content and a phrase book of ents, and keeps the
    /// entries that they use, most used first. It repeats this for the rounds of the effort, or
    /// until no entry drops. It returns the entries kept, and their uses in the last round (Go
    /// `refine`).
    fn refine<'e>(&self, content: &[u8], ents: &[&'e [u8]], level: Level) -> io::Result<Book<'e>> {
        let (mut ents, mut uses) = (ents.to_vec(), Vec::new());
        for _ in 0..self.rounds {
            let u = self.uses(&Blocks::Mem(&self.train), level, content, &ents)?;
            let n = ents.len();
            (ents, uses) = by_uses(&ents, &u);
            if ents.len() == n {
                break;
            }
        }
        Ok((ents, uses))
    }

    /// [`PhraseBuilder::refine_keyed`] at the levels that check phrase tables in the largest
    /// blocks, else [`PhraseBuilder::refine`] (Go `refineLevel`).
    fn refine_level<'e>(
        &self,
        content: &[u8],
        ents: &[&'e [u8]],
        level: Level,
    ) -> io::Result<Book<'e>> {
        match keys(level, self.block, content.len()) {
            Some(k) => self.refine_keyed(content, ents, level, k),
            None => self.refine(content, ents, level),
        }
    }

    /// [`PhraseBuilder::refine`] for a level whose parser checks the phrase tables k. A slot holds
    /// the entry with the lowest number of those whose first bytes hash there, so the parser never
    /// takes the others, and refine would drop them, also where one of them gains more. So this
    /// leaves out the entries that the tables can't hold, and gives each entry of a slot, up to
    /// [`SLOT_ROUNDS`] of them, the lowest number of the slot in turn. It then orders the entries
    /// of each slot by their uses there, and by the bytes those copied, refines both orders, and
    /// keeps the one that compresses the test blocks best: in Go, long entries gained more on JSON,
    /// frequent ones on logs. A slot is of the long table, or of the short one for entries shorter
    /// than its hash (Go `refineKeyed`).
    fn refine_keyed<'e>(
        &self,
        content: &[u8],
        ents: &[&'e [u8]],
        level: Level,
        k: Keys,
    ) -> io::Result<Book<'e>> {
        let least = if k.short > 0 {
            KEY_MIN
        } else {
            KEY_MIN.max(k.hash as usize)
        };
        let ents: Vec<&[u8]> = ents.iter().copied().filter(|e| e.len() >= least).collect();
        let (long, short) = (Hasher::new(k.hash, k.bits), Hasher::new(4, k.short.max(8)));
        // The entries of each slot, in order, and the slots in the order of their first entries.
        let mut slots: Vec<Vec<usize>> = Vec::new();
        let mut at = HashMap::new();
        for (i, e) in ents.iter().enumerate() {
            let mut first = [0; 8];
            let n = e.len().min(8);
            first[..n].copy_from_slice(&e[..n]);
            let v = u64::from_le_bytes(first);
            let key = if e.len() < k.hash as usize {
                (1 << k.bits) + short.hash(v)
            } else {
                long.hash(v)
            };
            let j = *at.entry(key).or_insert_with(|| {
                slots.push(Vec::new());
                slots.len() - 1
            });
            slots[j].push(i);
        }
        // The uses of each entry while it was first in its slot, or -1 if it never was.
        let mut slot_uses = vec![-1i64; ents.len()];
        for r in 0..SLOT_ROUNDS {
            // Entry r of each slot takes the number of its first.
            let mut order: Vec<usize> = (0..ents.len()).collect();
            let mut more = false;
            for s in &slots {
                if s.len() > r {
                    (order[s[0]], order[s[r]]) = (s[r], s[0]);
                }
                more |= s.len() > r + 1;
            }
            let uses = self.uses(
                &Blocks::Mem(&self.train),
                level,
                content,
                &pick(&ents, &order),
            )?;
            for s in &slots {
                if s.len() > r {
                    slot_uses[s[r]] = uses[s[0]] as i64;
                }
            }
            if !more {
                break;
            }
        }
        let mut best: Option<(Book<'_>, u64)> = None;
        let mut last: Vec<usize> = Vec::new();
        for copied in [false, true] {
            // The entries of each slot take its numbers in the order of their gain.
            let gain = |i: usize| {
                if copied && slot_uses[i] > 0 {
                    slot_uses[i] * ents[i].len() as i64
                } else {
                    slot_uses[i]
                }
            };
            let mut order = vec![0; ents.len()];
            for s in &slots {
                let mut by = s.clone();
                by.sort_by_key(|&x| Reverse(gain(x)));
                for (&j, &b) in s.iter().zip(&by) {
                    order[j] = b;
                }
            }
            if order == last {
                break;
            }
            let (refined, uses) = self.refine(content, &pick(&ents, &order), level)?;
            last = order;
            let d = temp(content, &refined)?;
            let size = encode_all(self.workers, &self.test, level, Some(&d))?
                + self.stored(content, &refined, &[], level);
            if best.as_ref().is_none_or(|b| size < b.1) {
                best = Some(((refined, uses), size));
            }
        }
        // Without entries, no order is tried.
        Ok(best.map_or_else(Default::default, |b| b.0))
    }

    /// Returns the entries of ents, which are ordered by their training uses, that the options
    /// keep, in the same order. content_size is the size of the test blocks with content alone. The
    /// uses were counted on scale times the bytes of the training blocks. The sizes it chooses by
    /// count the bytes of the dictionary where the builder does ([`PhraseBuilder::stored`]), with
    /// the entries of others that finish adds (Go `trim`).
    #[allow(clippy::too_many_arguments)]
    fn trim<'e>(
        &self,
        content: &[u8],
        ents: &[&'e [u8]],
        uses: &[u64],
        others: &[&[u8]],
        level: Level,
        content_size: u64,
        scale: u64,
    ) -> io::Result<Vec<&'e [u8]>> {
        let n = ents.len().min(self.entries);
        let (mut ents, mut uses) = (ents[..n].to_vec(), uses[..n].to_vec());
        let alone = content_size + self.stored(content, &[], others, level);
        if self.share == 0 && self.size == 0 {
            // The entries used at least u times in training are the first k: none, then for u = 4,
            // 2 and 1, times scale, and with more bytes counted also 1. None is the content alone,
            // as without a phrase book the fast levels take other encoders, which are stronger
            // without entries than those that take entries.
            let (mut ks, mut sizes) = (vec![0], vec![alone]);
            let mut k = 0;
            for u in [4 * scale, 2 * scale, scale, 1] {
                while k < n && uses[k] >= u {
                    k += 1;
                }
                if k == ks[ks.len() - 1] {
                    continue;
                }
                let d = temp(content, &layout(&ents[..k], level, k))?;
                sizes.push(
                    encode_all(self.workers, &self.test, level, Some(&d))?
                        + self.stored(content, &ents[..k], others, level),
                );
                ks.push(k);
            }
            ents.truncate(ks[choice(&sizes, level)]);
            return Ok(ents);
        }
        if self.share > 0 {
            let test_uses = self.uses(&self.test, level, content, &ents)?;
            let keep = by_share(&test_uses, self.share);
            (ents, uses) = (pick(&ents, &keep), pick(&uses, &keep));
        }
        if self.size > 0 {
            // Stored by store_smallest, the phrase book is no larger than stored by store_small.
            let keep = by_size(&ents, &uses, self.size, |ents| {
                section(&layout(ents, level, ents.len()), store_small).len()
            });
            ents = pick(&ents, &keep);
        }
        // As by default, the content alone stays a choice: the entries must save the minimum gain
        // of the level against it.
        if ents.is_empty() {
            return Ok(ents);
        }
        let d = temp(content, &layout(&ents, level, ents.len()))?;
        let size = encode_all(self.workers, &self.test, level, Some(&d))?
            + self.stored(content, &ents, others, level);
        if choice(&[alone, size], level) == 0 {
            return Ok(Vec::new());
        }
        Ok(ents)
    }

    /// Returns up to 65535 candidate entries of the training blocks, most often seen first, then
    /// by bytes (Go `collect`).
    ///
    /// The training blocks are cut into units (see [`UNIT`]), and each group of units is encoded
    /// at each collector level after the units before it, up to [`HISTORY`] bytes, as the content
    /// of a dictionary. Each match whose source lies before its own unit, either in that content
    /// or in an earlier unit of the group, gives its bytes, cut into pieces of up to 64 bytes from
    /// its start. Pieces of [`MIN_ENTRY`] bytes or more that are seen at least twice, counting each
    /// level, are candidates. So the candidates are strings that recur across units, within up to
    /// [`GROUP`] bytes.
    ///
    /// Memory: the units, the copies of a group per worker, and twice 16 bytes for each piece, at
    /// most one for each 4 bytes of the units at each level.
    fn collect(&self) -> io::Result<Vec<Vec<u8>>> {
        let mut units = Vec::with_capacity(samples::bytes(&self.train) as usize);
        // The start of each unit in units, then the end of the last.
        let mut starts = Vec::new();
        for t in &self.train {
            let step = if t.len() >= BIG_BLOCK { UNIT } else { t.len() };
            for c in t.chunks(step.max(1)) {
                starts.push(units.len());
                units.extend_from_slice(c);
            }
        }
        let n = starts.len();
        starts.push(units.len());
        // The first unit of each group, then n. A group and the history before it fit in a block.
        let mut groups = Vec::new();
        let mut u = 0;
        while u < n {
            groups.push(u);
            let start = starts[u];
            while u < n && starts[u] - start < GROUP {
                u += 1;
            }
        }
        groups.push(n);

        let gn = groups.len() - 1;
        let levels = self.collectors;
        let (units, starts, groups) = (&units, &starts, &groups);
        let found = parallel(
            self.workers,
            levels.len() * gn,
            || (Vec::new(), Vec::new(), Record::default()),
            |(occ, blk, rec), i| {
                let (level, g) = (levels[i / gn], i % gn);
                let (gs, ge) = (starts[groups[g]], starts[groups[g + 1]]);
                // An empty phrase book makes Balanced take its encoders of blocks of type 5, which
                // report their copies.
                let d = temp(&units[gs.saturating_sub(HISTORY)..gs], &[])?;
                rec.copies.get_or_insert_default();
                encode_rec(Some(&d), blk, &units[gs..ge], level, rec).map_err(|e| {
                    io::Error::other(format!(
                        "minlz: candidates of training bytes {gs}-{ge}: {e}"
                    ))
                })?;
                // A stored block copies nothing, whatever the encoder tried.
                if stored(blk) {
                    return Ok(());
                }
                // The last match that counts: its position, length and offset.
                let (mut m_pos, mut m_n, mut m_off) = (0, 0, 0);
                let mut u = groups[g];
                let flush = |occ: &mut Vec<Occ>, m_pos: usize, m_n: &mut usize| {
                    if *m_n > 0 {
                        cut(occ, units, gs + m_pos, *m_n);
                        *m_n = 0;
                    }
                };
                for c in rec.copies.as_deref().unwrap_or_default() {
                    let (pos, n, off) = (c.pos as usize, c.n as usize, c.off as usize);
                    // A repeat right after a match continues it.
                    if c.repeat && m_n > 0 && pos == m_pos + m_n && off == m_off {
                        m_n += n;
                        continue;
                    }
                    flush(occ, m_pos, &mut m_n);
                    while starts[u + 1] - gs <= pos {
                        u += 1;
                    }
                    if !c.repeat && (pos as isize - off as isize) < (starts[u] - gs) as isize {
                        (m_pos, m_n, m_off) = (pos, n, off);
                    }
                }
                flush(occ, m_pos, &mut m_n);
                Ok(())
            },
        )?;
        let mut all: Vec<Occ> = found.into_iter().flat_map(|f| f.0).collect();
        let at = |o: &Occ| &units[o.pos as usize..o.pos as usize + o.n as usize];
        all.sort_unstable_by(|x, y| x.h.cmp(&y.h).then_with(|| at(x).cmp(at(y))));
        let mut cands: Vec<(Occ, usize)> = Vec::new();
        let mut i = 0;
        while i < all.len() {
            let mut j = i + 1;
            while j < all.len() && all[j].h == all[i].h && at(&all[j]) == at(&all[i]) {
                j += 1;
            }
            if j - i >= 2 {
                cands.push((all[i], j - i));
            }
            i = j;
        }
        cands.sort_unstable_by(|x, y| y.1.cmp(&x.1).then_with(|| at(&x.0).cmp(at(&y.0))));
        cands.truncate(MAX_ENTRIES);
        Ok(cands.iter().map(|c| at(&c.0).to_vec()).collect())
    }
}

/// A piece of a match into earlier training data: its hash, and its position and length in the
/// units (Go `phraseOcc`).
#[derive(Clone, Copy)]
struct Occ {
    h: u64,
    pos: u32,
    n: u8,
}

/// Appends to occ the pieces of up to 64 bytes from the start of the match at `units[pos..pos +
/// n]`, without a last piece of less than [`MIN_ENTRY`] bytes (Go `phraseCut`).
fn cut(occ: &mut Vec<Occ>, units: &[u8], pos: usize, n: usize) {
    for p in (pos..pos + n).step_by(MAX_ENTRY) {
        let l = MAX_ENTRY.min(pos + n - p);
        if l >= MIN_ENTRY {
            occ.push(Occ {
                h: xxh3::hash(&units[p..p + l]),
                pos: p as u32,
                n: l as u8,
            });
        }
    }
}

/// Reports whether the block b, of an encode with or without a dictionary, is stored, so it has
/// no operations (Go `dictStored`).
pub(super) fn stored(b: &[u8]) -> bool {
    b.len() < 2 || b[1] == 0
}

/// Reports whether blocks of level copy entries of a phrase book: whether a block of 256 entries
/// of random bytes, which only entries compress, encodes as a block with entries (Go
/// `levelUsesEntries`).
pub(super) fn uses_entries(level: Level) -> Result<bool, Error> {
    let mut rng = Pcg::new(1, 2);
    let ents: Vec<Vec<u8>> = (0..256)
        .map(|_| [rng.uint64().to_le_bytes(), rng.uint64().to_le_bytes()].concat())
        .collect();
    let refs: Vec<&[u8]> = ents.iter().map(|e| &e[..]).collect();
    let d = temp(&[], &refs)?;
    let mut blk = Vec::new();
    encode(Some(&d), &mut blk, &ents.concat(), level)?;
    let typ = block::format::get_uvarint(&blk[1..]).map_or(0, |(v, _)| v >> 24);
    Ok(typ >= u64::from(crate::dict::SIMD_PHRASE_BLOCK_TYPE))
}

/// The phrase tables of a parser: the bytes and bits of the hash of its table, and the bits of
/// its short table of 4 bytes, or 0. A table holds entries of `max(KEY_MIN, hash)` bytes or more
/// (Go `phraseKey`).
#[derive(Clone, Copy)]
struct Keys {
    hash: u8,
    bits: u8,
    short: u8,
}

/// Returns the phrase tables that the parser of level checks in blocks of n bytes after c bytes of
/// content, or `None` if level checks no phrase tables (Go `phraseKeyOf`).
fn keys(level: Level, n: usize, c: usize) -> Option<Keys> {
    let (hash, bits, short) = match level {
        Level::Fastest | Level::Balanced => block::phrase_keys(level, n, c),
        _ => block::simd::phrase_keys(level, n, c)?,
    };
    Some(Keys { hash, bits, short })
}

/// Returns the entries of ents that have uses, most first and then by bytes, and their uses (Go
/// `entriesByUses`).
pub(super) fn by_uses<'e>(ents: &[&'e [u8]], uses: &[u64]) -> Book<'e> {
    let mut idx: Vec<usize> = (0..ents.len()).filter(|&i| uses[i] > 0).collect();
    idx.sort_unstable_by(|&x, &y| uses[y].cmp(&uses[x]).then_with(|| ents[x].cmp(ents[y])));
    (pick(ents, &idx), pick(uses, &idx))
}

/// Returns the index in sizes, the sizes of the test blocks with the content alone and then with
/// more entries each, that the default keeps at level: none unless the least size saves the
/// minimum gain of the level against the content alone, and otherwise the fewest entries within
/// the tolerance of the level of the least size that save the minimum gain too (Go
/// `phraseChoice`).
fn choice(sizes: &[u64], level: Level) -> usize {
    let sizes: Vec<i64> = sizes.iter().map(|&s| s as i64).collect();
    let least = *sizes.iter().min().expect("sizes");
    let (tol, gain) = tolerance(level);
    if least == sizes[0] || (sizes[0] - least) * 1000 < sizes[0] * gain {
        return 0;
    }
    let mut i = 1;
    while sizes[i] * 1000 > least * (1000 + tol) || (sizes[0] - sizes[i]) * 1000 < sizes[0] * gain {
        i += 1;
    }
    i
}

/// Returns, in permille, how much larger the default lets the test blocks of level be with fewer
/// entries, and the least gain against the content alone for which it keeps entries at all (Go
/// `phraseTolerance`). The fast levels pay for entries in encode time, with a budget of 1.5x at
/// most, so they keep fewer entries for 0.5%. Their minimum gains are about half of what a phrase
/// book needed to beat the next level without a dictionary, size per time, on 8 data sets in Go.
/// Smallest and Ultra have 2x, and keep any gain.
fn tolerance(level: Level) -> (i64, i64) {
    match level {
        Level::Smallest | Level::Ultra | Level::SmallestSimd | Level::UltraSimd => (0, 0),
        Level::SuperFastSimd | Level::SuperFastSimdDelta => (5, 30),
        Level::Fastest => (5, 15),
        Level::FastestSimd | Level::FastestSimdDelta => (5, 8),
        _ => (5, 3),
    }
}

/// Returns a dictionary of content and a phrase book of ents, which it stores as they are (Go
/// `phraseTemp`).
pub(super) fn temp(content: &[u8], ents: &[&[u8]]) -> Result<Dict, Error> {
    let book = section(ents, store_raw);
    super::super::parse(assemble(&store_raw(content), Some(&book)).into())
}

/// Returns the values of v at the indexes idx (Go `pickAt`).
fn pick<T: Copy>(v: &[T], idx: &[usize]) -> Vec<T> {
    idx.iter().map(|&i| v[i]).collect()
}

/// Returns the indexes of the entries whose uses are at least share millionths of all uses, in
/// order. With no uses at all, every entry has less (Go `entriesByShare`).
fn by_share(uses: &[u64], share: u64) -> Vec<usize> {
    let total: u128 = uses.iter().map(|&u| u128::from(u)).sum();
    (0..uses.len())
        .filter(|&i| uses[i] > 0 && u128::from(uses[i]) * 1_000_000 >= u128::from(share) * total)
        .collect()
}

/// Returns the indexes, in order, of the entries with the most uses per byte that size keeps at
/// most limit bytes. Each entry takes its length plus a length byte in the phrase book, and ties
/// go to more uses, then to bytes. The size of the first n entries of that order grows with n,
/// except where compression varies, so this finds the most entries that fit by bisection, among
/// sizes size measured (Go `entriesBySize`).
fn by_size(
    ents: &[&[u8]],
    uses: &[u64],
    limit: usize,
    mut size: impl FnMut(&[&[u8]]) -> usize,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..ents.len()).collect();
    // uses[x]/(len(x)+1) against uses[y]/(len(y)+1), in integers.
    order.sort_unstable_by(|&x, &y| {
        let vx = u128::from(uses[x]) * (ents[y].len() as u128 + 1);
        let vy = u128::from(uses[y]) * (ents[x].len() as u128 + 1);
        vy.cmp(&vx)
            .then_with(|| uses[y].cmp(&uses[x]))
            .then_with(|| ents[x].cmp(ents[y]))
    });
    let first = |n: usize| {
        let mut f = order[..n].to_vec();
        f.sort_unstable();
        f
    };
    let (mut lo, mut hi) = (0, order.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if size(&pick(ents, &first(mid))) <= limit {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    first(lo)
}

/// Returns ents with the entries of each cost class sorted by bytes. The blocks of level pay the
/// same for each number of a class, so this changes no block of Smallest and Ultra, and sorted
/// entries store smaller. The first own entries, those of level, are sorted apart from the others,
/// which stay after them: a slot of a phrase table holds the entry with the lowest number, so the
/// others only take the slots that own leave ([`DictBuilder::phrases_any_level`]) (Go
/// `phraseLayout`).
pub(super) fn layout<'e>(ents: &[&'e [u8]], level: Level, own: usize) -> Vec<&'e [u8]> {
    let mut out = ents.to_vec();
    let mut lo = 0;
    while lo < out.len() {
        let mut hi = class_end(lo, level.is_simd()).min(out.len());
        if lo < own {
            hi = hi.min(own);
        }
        out[lo..hi].sort_unstable();
        lo = hi;
    }
    out
}

/// Returns the end of the cost class of entry number i. In SIMD blocks, numbers 2^n-1 to
/// 2^(n+1)-2 share a token and n raw bits (`SPEC_DICT.md` 2.4). In classic blocks, numbers 0-63,
/// 64-255, 256-16383 and the rest cost the same, with and without literals before them (2.5) (Go
/// `phraseClassEnd`).
fn class_end(i: usize, simd: bool) -> usize {
    if simd {
        return (1 << (usize::BITS - (i + 1).leading_zeros())) - 1;
    }
    [64, 256, 1 << 14]
        .into_iter()
        .find(|&end| i < end)
        .unwrap_or(MAX_ENTRIES)
}

/// Returns the decoded phrase book of ents: their count, lengths and bytes (`SPEC_DICT.md` 1.4,
/// Go `phraseBookBytes`).
fn book_bytes(ents: &[&[u8]]) -> Vec<u8> {
    let mut b = Vec::with_capacity(2 + ents.len() + ents.iter().map(|e| e.len()).sum::<usize>());
    b.extend_from_slice(&(ents.len() as u16).to_le_bytes());
    b.extend(ents.iter().map(|e| e.len() as u8));
    for e in ents {
        b.extend_from_slice(e);
    }
    b
}

/// Returns the phrase book of ents as a section of a dictionary: the size of its block, then the
/// block, which store returns (Go `phraseSection`).
fn section(ents: &[&[u8]], store: impl Fn(&[u8]) -> Vec<u8>) -> Vec<u8> {
    let blk = store(&book_bytes(ents));
    let mut s = Vec::with_capacity(blk.len() + 10);
    block::format::put_uvarint(&mut s, blk.len() as u64);
    s.extend_from_slice(&blk);
    s
}

/// Stores b in a classic block that holds it as it is (Go `storeRaw`).
fn store_raw(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len() + 2);
    block::encode_uncompressed(&mut out, b);
    out
}

/// [`store_smallest`] without the Ultra levels and the stored block, for [`by_size`], which stores
/// a phrase book many times (Go `storeSmall`).
fn store_small(b: &[u8]) -> Vec<u8> {
    let (mut best, mut blk) = (Vec::new(), Vec::new());
    let fits = "a phrase book fits in a block";
    block::encode(&mut best, b, Level::Smallest).expect(fits);
    block::encode(&mut blk, b, Level::SmallestSimd).expect(fits);
    if blk.len() < best.len() { blk } else { best }
}

// Full builds take Miri hours, and the builder has no unsafe code: the encoders it runs are
// tested under Miri on their own.
#[cfg(all(test, not(miri)))]
mod tests;
