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

//! The builder of dictionary tables (`SPEC_DICT.md` 1.3), which SIMD blocks select instead of
//! coding their own (2.3), Go's `dict_build_tables.go`.
//!
//! The SIMD encoder gives it the counts of each stream it can code, a chunk's stream or a literal
//! block ([`TableEnt`]). A unit, such a stream, takes a table only if that codes it smaller than
//! storing it and than a new table of its own with the table's bytes. Tables are added greedily,
//! each saving the most given the ones before, then refit on the units that take them (Lloyd).
//! Then the tables are refit and pruned for what put does with them, which also decides code or
//! class lengths ([`tables`]).

use std::io;

use super::{Blocks, Record, encode_rec, parallel};
use crate::block::format::{get_uvarint, put_uvarint};
use crate::block::simd::model::{self, BLOCK_BITS, FAST_BLOCK_BITS};
use crate::block::simd::{CODE_BYTES, CODE_LENS, DELTA, ENT_TOKS, LITS, TOK};
use crate::dict::{
    Dict, FLAG_REPEAT, FLAG_TABLES, ID_SIZE, SIMD_DICT_BLOCK_TYPE, SIMD_PHRASE_BLOCK_TYPE,
};
use crate::{Level, pivco, xxh3};

/// The streams that have tables: tokens, literal lengths, offset symbols, escapes and literals.
const STREAMS: usize = LITS + 1;

/// The default number of units of each stream that the builder keeps (Go `dtUnits`).
const UNITS: usize = 4096;
/// Bounds the units whose own tables [`optimize`](Ctx::optimize) tries (Go `dtSeeds`).
const SEEDS: usize = 512;
/// Bound the refits of [`optimize`](Ctx::optimize) and [`lloyd`](Ctx::lloyd) (Go `dtRefits`,
/// `dtLloydRounds`).
const REFITS: usize = 20;
const LLOYD_ROUNDS: usize = 10;
/// Multiplies the counts that [`widen`] widens, so the values it adds get the longest codes (Go
/// `dtWidenScale`).
const WIDEN_SCALE: u64 = 1024;

/// The bytes that the builder counts for each table that a block builds, which a dictionary
/// table, built once per dictionary, saves the time of. In Go, on streams of 1 and 4 MiB blocks,
/// 8 made the test blocks both smaller and quicker to decode than 0; 64 saved a few more table
/// builds for a little size (Go `dtBuildCost`).
const BUILD_COST: usize = 8;

/// The most dictionary tables of each stream (`SPEC_DICT.md` 1.3, Go `dictTablesMax`).
const TABLES_MAX: [usize; STREAMS] = [4, 4, 4, 4, 3];

/// The stream of a chunk, or a literal block, that put can code, and what put did with it (Go
/// `dictTableEnt`).
pub(super) struct TableEnt {
    /// The stream, or DELTA for a block of delta literals.
    pub(super) layout: usize,
    /// The mode put chose, and what it stored: the data, and the bytes of a new table.
    pub(super) mode: usize,
    pub(super) size: usize,
    /// The counts of the values, as many as put's stream has.
    pub(super) h: Vec<u64>,
    /// The settings of the encoder that put chose with.
    pub(super) fast_code: usize,
    pub(super) table_bits: usize,
    pub(super) lit_save: u32,
}

/// What [`build_tables`] did (Go `dictTablesStats`).
#[derive(Default)]
pub(super) struct Stats {
    /// The size of the test blocks without and with the tables.
    pub(super) test: [u64; 2],
}

/// Returns the dictionary tables section of d, after its size (`SPEC_DICT.md` 1.3), for blocks like
/// train and test at the SIMD level. The tables are made from train, and each stream keeps those
/// that test blocks take, if they don't make test larger (see [`Sample::build`]). It returns `None`
/// if no table is kept. Tables d has are not used. At most max tables of each stream, within the
/// limits of the format (Go `buildDictTables`).
pub(super) fn build_tables(
    d: &Dict,
    train: &Blocks<'_>,
    test: &Blocks<'_>,
    level: Level,
    max: usize,
    workers: usize,
) -> io::Result<(Option<Vec<u8>>, Stats)> {
    let base = with_tables(d, None)?;
    let mut s = Sample::new(UNITS);
    encode(&base, train, level, workers, |ents| s.add(ents))?;
    s.build(&base, test, level, max, workers)
}

/// What the test blocks give with some tables: their size, and of each stream the size of their
/// units, the tables they build, and the units that take each dictionary table (Go `dtTestRun`).
#[derive(Clone, Copy, Default)]
struct TestRun {
    total: u64,
    size: [u64; STREAMS],
    builds: [usize; STREAMS],
    picks: [[usize; 4]; STREAMS],
}

/// Returns the dictionary table of stream k that the entry mode selects (`SPEC_DICT.md` 2.3, Go
/// `dtPicked`).
fn picked(k: usize, mode: usize) -> Option<usize> {
    let skip = 4 + usize::from(k == LITS);
    (mode >= 4)
        .then_some(mode)
        .and_then(|m| m.checked_sub(skip))
}

/// Encodes blocks with d at level, workers at a time, and gives f the streams that the encoder
/// could code in each block that is a block of type 2 or 4, in block order. It returns the size of
/// the encoded blocks (Go `dtEncode`).
fn encode(
    d: &Dict,
    blocks: &Blocks<'_>,
    level: Level,
    workers: usize,
    mut f: impl FnMut(&[TableEnt]),
) -> io::Result<u64> {
    let mut total = 0;
    blocks.each(|bs| {
        // A record for 4 blocks of each worker.
        for batch in bs.chunks(4 * workers.clamp(1, bs.len())) {
            let mut done = parallel(
                workers,
                batch.len(),
                || (Vec::new(), Vec::new()),
                |(dst, out): &mut (Vec<u8>, Vec<(usize, usize, Record)>), i| {
                    let mut rec = Record {
                        tables: true,
                        ..Record::default()
                    };
                    encode_rec(Some(d), dst, batch[i], level, &mut rec)?;
                    // A stored block was not coded, whatever the encoder tried.
                    let typ = get_uvarint(&dst[1..]).map(|(v, _)| v >> 24);
                    if typ != Some(SIMD_DICT_BLOCK_TYPE.into())
                        && typ != Some(SIMD_PHRASE_BLOCK_TYPE.into())
                    {
                        rec.streams.clear();
                    }
                    out.push((i, dst.len(), rec));
                    Ok(())
                },
            )?
            .into_iter()
            .flat_map(|s| s.1)
            .collect::<Vec<_>>();
            done.sort_unstable_by_key(|r| r.0);
            for (_, size, rec) in &done {
                total += *size as u64;
                f(&rec.streams);
            }
        }
        Ok(())
    })?;
    Ok(total)
}

/// A unit of the builder: the stream of a chunk, or a literal block, that the encoder can code (Go
/// `dtUnit`).
struct Unit {
    /// The values that the unit has, ascending, and their counts.
    vals: Vec<u8>,
    cnts: Vec<u32>,
    /// The number of values.
    n: usize,
    /// What put needs to choose for the unit: its code must take fewer bytes than limit,
    /// block_bits estimates the overhead of a pivco block, and with fast, a table that beats
    /// storing stops new tables. own holds the new tables it tries, code and class lengths.
    limit: usize,
    block_bits: usize,
    fast: bool,
    own: [Own; 2],
}

/// A new table of a unit: the bits of its code and of its bytes, as put estimates them, if put
/// tries it, and its size with its bytes, if it codes the unit.
#[derive(Clone, Copy, Default)]
struct Own {
    est: Option<usize>,
    size: Option<usize>,
}

/// What put takes for a unit: storing it, a new table of code lengths or of class lengths, or a
/// dictionary table.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pick {
    Stored,
    Own(usize),
    Dict,
}

/// Returns the size of the number of values that a pivco block of stream k stores before it
/// (`SPEC_SIMD.md` 2.2, Go `dtHdr`).
fn hdr(k: usize) -> usize {
    if k == TOK || k == LITS { 2 } else { 0 }
}

/// Returns the bits of h coded with lens.
fn bits_of(lens: &[u8; 256], h: &[u64; 256]) -> usize {
    h.iter()
        .zip(lens)
        .map(|(&c, &l)| c as usize * l as usize)
        .sum()
}

impl Unit {
    /// Returns the unit of e, of stream k (Go `newDTUnit`).
    fn new(k: usize, e: &TableEnt) -> Unit {
        let mut h = [0u64; 256];
        let (mut vals, mut cnts, mut n) = (Vec::new(), Vec::new(), 0);
        for (v, &c) in e.h.iter().enumerate() {
            if c != 0 {
                vals.push(v as u8);
                cnts.push(c as u32);
                h[v] = c;
                n += c as usize;
            }
        }
        let fast = e.fast_code != 0;
        let mut limit = n;
        if k == LITS && e.lit_save > 0 {
            limit -= n >> e.lit_save;
        }
        let mut own = [Own::default(); 2];
        for (i, o) in own.iter_mut().enumerate() {
            // The tokens of a block with entries have the own tables of 200 values (SPEC_DICT.md
            // 2.4), as put gave them.
            let t = if i == 0 {
                model::code(&h, e.h.len())
            } else {
                model::class(e.layout, &h, e.h.len())
            };
            let mut pt = pivco::Table::default();
            if pt.set_lengths(&t.lens).is_err() {
                continue;
            }
            let size = pt.block_size(&h).expect("a code for each value");
            o.size = Some(hdr(k) + size + t.bytes.len());
            if i == 0 && n >= e.fast_code || i == 1 && (!fast || n < e.fast_code) {
                o.est = Some(bits_of(&t.lens, &h) + e.table_bits + 8 * t.bytes.len());
            }
        }
        Unit {
            vals,
            cnts,
            n,
            limit,
            block_bits: if fast { FAST_BLOCK_BITS } else { BLOCK_BITS },
            fast,
            own,
        }
    }

    /// Returns the counts of the unit.
    fn hist(&self) -> [u64; 256] {
        let mut h = [0; 256];
        for (&v, &c) in self.vals.iter().zip(&self.cnts) {
            h[v as usize] = u64::from(c);
        }
        h
    }

    /// Returns the bits of the codes of the unit with t, or `None` if t has no code for one of its
    /// values.
    fn est(&self, t: &Tab) -> Option<usize> {
        let mut bits = 0;
        for (&v, &c) in self.vals.iter().zip(&self.cnts) {
            match t.lens[v as usize] {
                0 => return None,
                l => bits += l as usize * c as usize,
            }
        }
        Some(bits)
    }

    /// Returns the size of the unit coded with t, which has a code for each of its values: the
    /// pivco block and the number of values that tokens and literals store before it.
    fn coded(&self, k: usize, t: &Tab, sc: &mut [u64; 256]) -> usize {
        for (&v, &c) in self.vals.iter().zip(&self.cnts) {
            sc[v as usize] = u64::from(c);
        }
        let s = t.t.block_size(sc).expect("a code for each value");
        for &v in &self.vals {
            sc[v as usize] = 0;
        }
        hdr(k) + s
    }

    /// Returns the size of the unit coded with t, if it is below limit. A pivco block holds at
    /// least the bits of its codes, so most tables that can't beat limit are rejected without
    /// sizing the block.
    fn cost(&self, k: usize, t: &Tab, limit: usize, sc: &mut [u64; 256]) -> Option<usize> {
        let bits = self.est(t)?;
        if hdr(k) + (bits >> 3) >= limit {
            return None;
        }
        Some(self.coded(k, t, sc)).filter(|&s| s < limit)
    }

    /// Returns what put takes for the unit when est is the estimate of the best dictionary table.
    fn pick(&self, est: Option<usize>) -> Pick {
        let (mut p, mut bits) = (Pick::Stored, 8 * self.limit);
        if let Some(e) = est
            && e + self.block_bits < bits
        {
            (p, bits) = (Pick::Dict, e + self.block_bits);
        }
        if !self.fast || p == Pick::Stored {
            for (i, o) in self.own.iter().enumerate() {
                if let Some(e) = o.est
                    && e + self.block_bits < bits
                {
                    (p, bits) = (Pick::Own(i), e + self.block_bits);
                }
            }
        }
        p
    }

    /// Returns the size of the unit when put takes p, with dict the size of the unit coded with
    /// the dictionary table. put stores a unit that doesn't code smaller than its limit.
    fn size(&self, p: Pick, dict: usize) -> usize {
        let s = match p {
            Pick::Stored => self.n,
            Pick::Own(i) => self.own[i].size.expect("a table put tries codes the unit"),
            Pick::Dict => dict,
        };
        if s >= self.limit { self.n } else { s }
    }

    /// Returns what the unit costs when put takes p: its size, and [`BUILD_COST`] if that builds
    /// a table.
    fn price(&self, p: Pick, dict: usize) -> usize {
        let s = self.size(p, dict);
        if matches!(p, Pick::Own(_)) && s < self.n {
            s + BUILD_COST
        } else {
            s
        }
    }

    /// Returns what the unit costs without dictionary tables: the least of storing it and coding
    /// it with a new table of its own, code or class lengths, with the table's bytes and
    /// [`BUILD_COST`], or with real, what put makes it.
    fn start(&self, real: bool) -> usize {
        if real {
            return self.price(self.pick(None), 0);
        }
        self.own
            .iter()
            .filter_map(|o| o.size)
            .map(|s| s + BUILD_COST)
            .fold(self.n, usize::min)
    }

    /// Returns what the unit costs if the encoder also has table t, given what it costs with the
    /// tables before t, cost, and the estimate of the best of those, est. It returns the unit's
    /// cost, the estimate of the best table, and whether the unit takes t. Without real, the unit
    /// takes t if that makes it smaller, and est is not used.
    fn with(
        &self,
        k: usize,
        t: &Tab,
        cost: usize,
        est: Option<usize>,
        real: bool,
        sc: &mut [u64; 256],
    ) -> (usize, Option<usize>, bool) {
        if !real {
            return match self.cost(k, t, cost, sc) {
                Some(s) => (s, est, true),
                None => (cost, est, false),
            };
        }
        // put takes the first of the dictionary tables with the least estimate.
        let Some(e) = self.est(t).filter(|&e| est.is_none_or(|x| e < x)) else {
            return (cost, est, false);
        };
        match self.pick(Some(e)) {
            Pick::Dict => (self.price(Pick::Dict, self.coded(k, t, sc)), Some(e), true),
            p => (self.price(p, 0), Some(e), false),
        }
    }
}

/// A dictionary table of the builder (Go `dtTable`).
#[derive(Clone)]
struct Tab {
    /// CODE_LENS, CLASS_LENS or DELTA_LENS.
    mode: usize,
    lens: [u8; 256],
    /// The class lengths of modes CLASS_LENS and DELTA_LENS, as the tables section stores them.
    b: Vec<u8>,
    t: pivco::Table,
}

/// Returns the table of the code lengths of the counts h, or `None` if h has none (Go `dtCode`).
fn code(h: &[u64; 256]) -> Option<Tab> {
    let mut t = Tab {
        mode: CODE_LENS,
        lens: [0; 256],
        b: Vec::new(),
        t: pivco::Table::default(),
    };
    (pivco::build_lengths(h, &mut t.lens) && t.t.set_lengths(&t.lens).is_ok()).then_some(t)
}

/// Returns the table of the class lengths of layout for the counts h of stream k, which must not
/// be empty. Token tables have the layout of blocks of type 4 (`SPEC_DICT.md` 2.4): the entry groups
/// have codes for the entries of h, and the flag code of entries has codes for flags 0 and 2 (Go
/// `dtClass`).
fn class(k: usize, layout: usize, h: &[u64; 256]) -> Tab {
    let syms = if k == TOK {
        ENT_TOKS
    } else {
        2 * CODE_BYTES[k]
    };
    let n = model::class(layout, h, syms);
    let mut t = pivco::Table::default();
    t.set_lengths(&n.lens).expect("valid class lengths");
    Tab {
        mode: n.mode,
        lens: n.lens,
        b: n.bytes,
        t,
    }
}

impl Tab {
    /// Returns the size of the table, of stream k, in the tables section.
    fn bytes(&self, k: usize) -> usize {
        match () {
            _ if self.mode != CODE_LENS => 1 + self.b.len(),
            _ if k == TOK => 1 + 100,
            _ => 1 + CODE_BYTES[k],
        }
    }
}

/// Returns the counts of the units us that sel selects, or of all of them (Go `dtSum`).
fn sum(us: &[Unit], sel: Option<&[bool]>) -> [u64; 256] {
    let mut h = [0; 256];
    for (i, u) in us.iter().enumerate() {
        if sel.is_none_or(|s| s[i]) {
            for (&v, &c) in u.vals.iter().zip(&u.cnts) {
                h[v as usize] += u64::from(c);
            }
        }
    }
    h
}

/// Returns the values that the units us have (Go `dtUsed`).
fn used(us: &[Unit]) -> [bool; 256] {
    let mut used = [false; 256];
    for u in us {
        for &v in &u.vals {
            used[v as usize] = true;
        }
    }
    used
}

/// Returns h with a small count for every value that used has, so its table fits h, and also
/// codes the values of the other units (Go `dtWiden`).
fn widen(h: &[u64; 256], used: &[bool; 256]) -> [u64; 256] {
    let mut w = *h;
    for (c, &u) in w.iter_mut().zip(used) {
        *c *= WIDEN_SCALE;
        if *c == 0 && u {
            *c = 1;
        }
    }
    w
}

/// What each unit costs, the estimate of its best table, the table it takes, and the total.
type Costs = (Vec<usize>, Vec<Option<usize>>, Vec<Option<usize>>, usize);

/// The context of the clustering of the units of a stream.
struct Ctx<'a> {
    /// The stream.
    k: usize,
    us: &'a [Unit],
    /// The values that the units have.
    used: [bool; 256],
    /// Scratch counts, all 0 between uses.
    sc: [u64; 256],
}

impl Ctx<'_> {
    /// Returns the bytes that t saves on the units over what the tables before it make them cost,
    /// cost, where est has the estimates of their best tables, and which units take t (Go
    /// `dtSave`).
    fn save(
        &mut self,
        t: &Tab,
        cost: &[usize],
        est: &[Option<usize>],
        real: bool,
    ) -> (i64, Vec<bool>) {
        let (mut save, mut take) = (0i64, vec![false; self.us.len()]);
        for (i, u) in self.us.iter().enumerate() {
            let (c, _, takes) = u.with(self.k, t, cost[i], est[i], real, &mut self.sc);
            save += cost[i] as i64 - c as i64;
            take[i] = takes;
        }
        (save, take)
    }

    /// Returns the table that saves the most on the units, which cost cost without it, with what
    /// it saves and the units that take it. est has the estimates of their best tables. The
    /// candidates are the table of all units, the table of each unit, at most [`SEEDS`] spread
    /// over them, then refits on the units that take the best one, also widened, while one saves
    /// more (Go `dtOptimize`).
    fn optimize(
        &mut self,
        cost: &[usize],
        est: &[Option<usize>],
        real: bool,
    ) -> Option<(Tab, i64)> {
        type Best = Option<(Tab, i64, Vec<bool>)>;
        let try_tab = |c: &mut Self, best: &mut Best, t: Option<Tab>| {
            let Some(t) = t else { return false };
            let (s, take) = c.save(&t, cost, est, real);
            if s > best.as_ref().map_or(0, |b| b.1) {
                *best = Some((t, s, take));
                return true;
            }
            false
        };
        let mut best: Best = None;
        try_tab(self, &mut best, code(&sum(self.us, None)));
        let seeds = self.us.len().min(SEEDS);
        for i in 0..seeds {
            try_tab(
                self,
                &mut best,
                code(&self.us[i * self.us.len() / seeds].hist()),
            );
        }
        for _ in 0..REFITS {
            let Some(take) = best.as_ref().map(|b| b.2.clone()) else {
                break;
            };
            let h = sum(self.us, Some(&take));
            let a = try_tab(self, &mut best, code(&h));
            let b = try_tab(self, &mut best, code(&widen(&h, &self.used)));
            if !a && !b {
                break;
            }
        }
        best.map(|b| (b.0, b.1))
    }

    /// Returns what each unit costs with tables, the estimate of its best table, the table it
    /// takes, and the total (Go `dtCosts`).
    fn costs(&mut self, tables: &[Tab], real: bool) -> Costs {
        let mut cost: Vec<usize> = self.us.iter().map(|u| u.start(real)).collect();
        let (mut est, mut pick) = (vec![None; self.us.len()], vec![None; self.us.len()]);
        for (j, t) in tables.iter().enumerate() {
            for (i, u) in self.us.iter().enumerate() {
                let takes;
                (cost[i], est[i], takes) = u.with(self.k, t, cost[i], est[i], real, &mut self.sc);
                if takes {
                    pick[i] = Some(j);
                }
            }
        }
        let total = cost.iter().sum();
        (cost, est, pick, total)
    }

    /// Returns up to n tables for the units, each saving the most over the units' costs given the
    /// tables before it, refit by [`Ctx::lloyd`]. With real, units cost what put makes them, else
    /// the least of their exact sizes (Go `dtCluster`).
    fn cluster(&mut self, n: usize, real: bool) -> Vec<Tab> {
        if self.us.is_empty() || n == 0 {
            return Vec::new();
        }
        let mut tables = Vec::new();
        for _ in 0..n {
            let (cost, est, _, _) = self.costs(&tables, real);
            match self.optimize(&cost, &est, real) {
                Some((t, save)) if save > 0 => tables.push(t),
                _ => break,
            }
        }
        self.lloyd(tables, real)
    }

    /// Fits the tables to what put does with them with [`Ctx::lloyd`], then drops tables, the last
    /// first, while that doesn't make the units and the tables larger (Go `dtRefine`).
    fn refine(&mut self, tables: Vec<Tab>) -> Vec<Tab> {
        let mut tables = self.lloyd(tables, true);
        let mut total = self.total(&tables);
        for j in (0..tables.len()).rev() {
            let mut rest = tables.clone();
            rest.remove(j);
            let t = self.total(&rest);
            if t <= total {
                (tables, total) = (rest, t);
            }
        }
        tables
    }

    /// Returns the size of the units, as put codes them with tables, and of the tables (Go
    /// `dtTotal`).
    fn total(&mut self, tables: &[Tab]) -> usize {
        let total = self.costs(tables, true).3;
        total + tables.iter().map(|t| t.bytes(self.k)).sum::<usize>()
    }

    /// Has the units take their best table, and refits each table on its units, plain or widened,
    /// while that lowers the total. With real, the units cost what put makes them, the tables
    /// count too, and refits also try class lengths, of the delta layout too for the literals (Go
    /// `dtLloyd`).
    fn lloyd(&mut self, mut tables: Vec<Tab>, real: bool) -> Vec<Tab> {
        let costs = |c: &mut Self, tables: &[Tab]| {
            let (_, _, pick, total) = c.costs(tables, real);
            if real {
                (pick, c.total(tables))
            } else {
                (pick, total)
            }
        };
        let (mut pick, mut total) = costs(self, &tables);
        for _ in 0..LLOYD_ROUNDS {
            let mut improved = false;
            for j in 0..tables.len() {
                let sel: Vec<bool> = pick.iter().map(|&p| p == Some(j)).collect();
                if !sel.contains(&true) {
                    continue;
                }
                let h = sum(self.us, Some(&sel));
                let mut cands = vec![code(&h), code(&widen(&h, &self.used))];
                if real {
                    cands.push(Some(class(self.k, self.k, &h)));
                    if self.k == LITS {
                        cands.push(Some(class(self.k, DELTA, &h)));
                    }
                }
                for cand in cands.into_iter().flatten() {
                    let old = std::mem::replace(&mut tables[j], cand);
                    let (p, t) = costs(self, &tables);
                    if t < total {
                        (pick, total, improved) = (p, t, true);
                    } else {
                        tables[j] = old;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        tables
    }
}

/// Returns up to n tables for the units us of stream k. It clusters twice, with the units costing
/// the least of their exact sizes, and costing what put makes them, refines both with what put
/// makes them, and returns the one that makes the units and the tables smaller (Go `dtTables`).
fn tables(k: usize, us: &[Unit], n: usize) -> Vec<Tab> {
    let mut c = Ctx {
        k,
        us,
        used: used(us),
        sc: [0; 256],
    };
    let mut best: Option<(Vec<Tab>, usize)> = None;
    for real in [false, true] {
        let cl = c.cluster(n, real);
        let ts = c.refine(cl);
        let t = c.total(&ts);
        if best.as_ref().is_none_or(|b| t < b.1) {
            best = Some((ts, t));
        }
    }
    best.expect("two clusterings").0
}

/// Keeps an evenly spread sample of the units of each stream, at most max: every stride-th unit,
/// where the stride doubles, keeping every other unit, when more are kept (Go `dtSample`).
struct Sample {
    max: usize,
    stream: [SampleStream; STREAMS],
}

#[derive(Default)]
struct SampleStream {
    units: Vec<Unit>,
    seen: usize,
    stride: usize,
}

impl Sample {
    fn new(max: usize) -> Sample {
        Sample {
            max,
            stream: Default::default(),
        }
    }

    /// Adds the units of a block, in block order.
    fn add(&mut self, ents: &[TableEnt]) {
        for e in ents {
            let k = e.layout.min(LITS);
            let ss = &mut self.stream[k];
            ss.stride = ss.stride.max(1);
            if ss.seen.is_multiple_of(ss.stride) {
                ss.units.push(Unit::new(k, e));
                if ss.units.len() > self.max {
                    // The units kept were seen at multiples of the stride, so these are at
                    // multiples of twice it.
                    let n = ss.units.len().div_ceil(2);
                    for j in 0..n {
                        ss.units.swap(j, 2 * j);
                    }
                    ss.units.truncate(n);
                    ss.stride *= 2;
                }
            }
            ss.seen += 1;
        }
    }

    /// Returns the tables section for the units, which the training blocks gave with base, a
    /// dictionary without tables, as [`build_tables`] does. It builds tables for at most 1, 2 and
    /// max tables per stream, and each stream keeps the set that leaves its units of the test
    /// blocks the fewest tables to build, of those that don't make them larger, then the one that
    /// makes them smallest, then the one with the fewest tables. Of that set, it keeps the tables
    /// that the units take (Go `dtSample.build`).
    fn build(
        &self,
        base: &Dict,
        test: &Blocks<'_>,
        level: Level,
        max: usize,
        workers: usize,
    ) -> io::Result<(Option<Vec<u8>>, Stats)> {
        let mut st = Stats::default();
        let most = if max > 0 { max.min(4) } else { 4 };
        let mut sizes = vec![1, most.min(2), most];
        sizes.dedup();
        // sets[i] has the tables of each stream when it may have sizes[i].
        let jobs: Vec<(usize, usize)> = (0..sizes.len())
            .flat_map(|i| (0..STREAMS).map(move |k| (i, k)))
            .collect();
        let built = parallel(
            workers,
            jobs.len(),
            Vec::new,
            |out: &mut Vec<(usize, Vec<Tab>)>, j| {
                let (i, k) = jobs[j];
                out.push((
                    j,
                    tables(k, &self.stream[k].units, sizes[i].min(TABLES_MAX[k])),
                ));
                Ok(())
            },
        )?;
        let mut sets: Vec<[Vec<Tab>; STREAMS]> =
            (0..sizes.len()).map(|_| Default::default()).collect();
        for (j, ts) in built.into_iter().flatten() {
            let (i, k) = jobs[j];
            sets[i][k] = ts;
        }
        let run = |d: &Dict| {
            let mut r = TestRun::default();
            r.total = encode(d, test, level, workers, |ents| {
                for e in ents {
                    let k = e.layout.min(LITS);
                    r.size[k] += e.size as u64;
                    if let Some(i) = picked(k, e.mode) {
                        r.picks[k][i] += 1;
                    } else if e.mode >= CODE_LENS {
                        r.builds[k] += 1;
                    }
                }
            })?;
            io::Result::Ok(r)
        };
        let none = run(base)?;
        st.test[0] = none.total;
        st.test[1] = none.total;
        let mut tabs: [Vec<Tab>; STREAMS] = Default::default();
        let mut best = none;
        for set in &sets {
            if count(set) == 0 {
                continue;
            }
            let r = run(&with_tables(base, Some(&section(set)))?)?;
            for (k, ts) in set.iter().enumerate() {
                if r.size[k] > none.size[k]
                    || r.builds[k] > best.builds[k]
                    || r.builds[k] == best.builds[k] && r.size[k] >= best.size[k]
                {
                    continue;
                }
                (best.size[k], best.builds[k]) = (r.size[k], r.builds[k]);
                tabs[k] = ts
                    .iter()
                    .zip(r.picks[k])
                    .filter(|(_, p)| *p > 0)
                    .map(|(t, _)| t.clone())
                    .collect();
            }
        }
        if count(&tabs) == 0 {
            return Ok((None, st));
        }
        let sec = section(&tabs);
        let r = run(&with_tables(base, Some(&sec))?)?;
        // A block that the tables make stored drops out of the sizes of the streams, but not of
        // the total.
        if r.total > none.total {
            return Ok((None, st));
        }
        st.test[1] = r.total;
        Ok((Some(sec), st))
    }
}

/// Returns the number of tables of tabs (Go `dtCount`).
fn count(tabs: &[Vec<Tab>; STREAMS]) -> usize {
    tabs.iter().map(Vec::len).sum()
}

/// Returns the tables section after its size (`SPEC_DICT.md` 1.3). Token tables have the range of
/// blocks of type 4 (2.4) (Go `dtSection`).
fn section(tabs: &[Vec<Tab>; STREAMS]) -> Vec<u8> {
    let mut b: Vec<u8> = tabs.iter().map(|ts| ts.len() as u8).collect();
    for (k, ts) in tabs.iter().enumerate() {
        for t in ts {
            b.push(t.mode as u8);
            if t.mode != CODE_LENS {
                b.extend_from_slice(&t.b);
                continue;
            }
            let n = if k == TOK { 200 } else { 2 * CODE_BYTES[k] };
            b.extend_from_slice(&model::nibbles(&t.lens[..n]));
        }
    }
    b
}

/// Returns d with the tables section b, after its size (`SPEC_DICT.md` 1.3), in place of the
/// tables it has, or without tables if b is `None`, and without a comment (Go `withTables`).
pub(super) fn with_tables(d: &Dict, b: Option<&[u8]>) -> Result<Dict, crate::Error> {
    let bare = d.bare();
    let (mut flags, mut rest) = (bare[ID_SIZE], &bare[ID_SIZE + 1..]);
    let mut out = Vec::with_capacity(bare.len() + 10 + b.map_or(0, <[u8]>::len));
    out.extend_from_slice(&[0; ID_SIZE + 1]);
    // d was parsed, so its varints are valid.
    if flags & FLAG_REPEAT != 0 {
        let (_, n) = get_uvarint(rest).expect("a parsed repeat position");
        out.extend_from_slice(&rest[..n]);
        rest = &rest[n..];
    }
    if flags & FLAG_TABLES != 0 {
        let (v, n) = get_uvarint(rest).expect("a parsed tables section");
        rest = &rest[n + v as usize..];
    }
    flags &= !FLAG_TABLES;
    if let Some(b) = b {
        flags |= FLAG_TABLES;
        put_uvarint(&mut out, b.len() as u64);
        out.extend_from_slice(b);
    }
    out[ID_SIZE] = flags;
    out.extend_from_slice(rest);
    let id = xxh3::hash(&out[ID_SIZE..]);
    out[..ID_SIZE].copy_from_slice(&id.to_le_bytes());
    super::super::parse(out.into())
}

// Full builds take Miri hours, and the builder has no unsafe code: the encoders it runs are
// tested under Miri on their own.
#[cfg(all(test, not(miri)))]
mod tests;
