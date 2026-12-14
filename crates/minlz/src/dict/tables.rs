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

//! Dictionary tables (`SPEC_DICT.md` 1.3), port of Go's `dict_tables.go`.

use crate::Error;
use crate::block::simd::{CLASS_LENS, CODE_LENS, DELTA_LENS, LITS, TOK, table_lens};
use crate::pivco;

/// The dictionary tables, built once, so blocks select them by reference (Go `dictTables`).
pub(crate) struct DictTables {
    /// The tables of each stream: tokens, literal lengths, offset symbols, escapes and literals.
    tab: [Vec<pivco::Table>; LITS + 1],
}

impl DictTables {
    /// Checks and builds the tables section b, after its size (Go `parseDictTables`).
    /// Token tables always have the range of blocks of type 4 (`SPEC_DICT.md` 2.4).
    pub(crate) fn parse(b: &[u8]) -> Result<DictTables, Error> {
        let corrupt = || Error::Corrupt("invalid dictionary tables");
        let (counts, mut b) = b.split_first_chunk::<{ LITS + 1 }>().ok_or_else(corrupt)?;
        let mut tab: [Vec<pivco::Table>; LITS + 1] = Default::default();
        for (k, &c) in counts.iter().enumerate() {
            if c > 4 || k == LITS && c > 3 {
                return Err(corrupt());
            }
        }
        for (k, &c) in counts.iter().enumerate() {
            for _ in 0..c {
                let (&mode, rest) = b.split_first().ok_or_else(corrupt)?;
                let mode = mode as usize;
                if mode != CODE_LENS && mode != CLASS_LENS && (mode != DELTA_LENS || k != LITS) {
                    return Err(corrupt());
                }
                let mut lens = [0u8; 256];
                let n = table_lens(k, mode, rest, k == TOK, &mut lens).ok_or_else(corrupt)?;
                let mut t = pivco::Table::default();
                t.set_lengths(&lens).map_err(|_| corrupt())?;
                tab[k].push(t);
                b = &rest[n..];
            }
        }
        if !b.is_empty() {
            return Err(corrupt());
        }
        Ok(DictTables { tab })
    }

    /// The number of tables of each stream.
    pub(crate) fn counts(&self) -> [usize; LITS + 1] {
        self.tab.each_ref().map(Vec::len)
    }

    /// The code lengths of the tables of each stream.
    #[cfg(fuzzing)]
    pub(crate) fn lens(&self) -> [Vec<[u8; 256]>; LITS + 1] {
        self.tab
            .each_ref()
            .map(|ts| ts.iter().map(|t| *t.lens()).collect())
    }

    /// Returns the table that the entry mode, 4-7, selects for stream k, if the dictionary has it
    /// (`SPEC_DICT.md` 2.3): table mode-4 of chunk streams, and mode-5 of the literals, whose
    /// mode 4 is the delta layout.
    pub(crate) fn select(&self, k: usize, mode: usize) -> Option<&pivco::Table> {
        self.tab[k].get(mode - 4 - usize::from(k == LITS))
    }

    /// The tables of stream k, which entries select with mode [`DictTables::mode`].
    pub(crate) fn stream(&self, k: usize) -> &[pivco::Table] {
        &self.tab[k]
    }

    /// The entry mode that selects table i of stream k, as [`DictTables::select`] reads it.
    pub(crate) fn mode(k: usize, i: usize) -> usize {
        4 + i + usize::from(k == LITS)
    }
}
