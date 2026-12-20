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

//! Go's tests of the table builder that need no encodes (`dict_test.go`). `tests/dict_build.rs`
//! checks the tables against Go's.

use super::*;
use crate::pcg::Pcg;

/// A uniform float in [0, 1).
fn float(rng: &mut Pcg) -> f64 {
    (rng.uint64() >> 11) as f64 / (1u64 << 53) as f64
}

/// A unit of literals with the counts h.
fn lits(h: &[u64; 256]) -> Unit {
    Unit::new(
        LITS,
        &TableEnt {
            layout: LITS,
            mode: 0,
            size: 0,
            h: h.to_vec(),
            fast_code: 0,
            table_bits: 0,
            lit_save: 0,
        },
    )
}

/// Go `TestDictTablesBound`: the size of a block that a table codes holds at least the bits of
/// its codes, which [`Unit::cost`] relies on.
#[test]
fn bound() {
    let mut rng = Pcg::new(1, 1);
    let n = if cfg!(debug_assertions) { 300 } else { 3000 };
    for i in 0..n {
        let (mut h, mut w) = ([0u64; 256], [0u64; 256]);
        let vals = if i % 10 == 0 {
            1 + i % 3
        } else {
            1 + (rng.uint64() % 256) as usize
        };
        for _ in 0..1 + rng.uint64() % pivco::MAX_BLOCK_SIZE as u64 {
            let (a, b) = (rng.uint64() as usize % vals, rng.uint64() as usize % vals);
            h[a.min(b)] += 1;
        }
        // The table codes the values of h, and more.
        for v in 0..vals {
            w[v] = h[v] + rng.uint64() % 4;
        }
        let t = code(&w).unwrap();
        let s = t.t.block_size(&h).unwrap();
        assert!(8 * s >= bits_of(&t.lens, &h), "case {i}");
    }
}

/// Go `TestDictTablesCluster`: literal blocks of three distributions cluster into three tables,
/// each taken by all the blocks of one distribution. A fourth table may split a distribution, but
/// no table mixes them.
#[test]
fn cluster() {
    let mut rng = Pcg::new(1, 1);
    let mut us = Vec::new();
    let mut dist = Vec::new();
    for i in 0..150 {
        let mut h = [0u64; 256];
        for _ in 0..1000 + rng.uint64() % 3000 {
            let e = -(1.0 - float(&mut rng)).ln();
            let v = match i % 3 {
                0 => b'a' + (e * 4.0).min(25.0) as u8,
                1 => 0x80 + (rng.uint64() % 64) as u8,
                _ => b"0123456789,."[((e * 3.0) as usize).min(11)],
            };
            h[v as usize] += 1;
        }
        us.push(lits(&h));
        dist.push(i % 3);
    }
    let mut c = Ctx {
        k: LITS,
        us: &us,
        used: used(&us),
        sc: [0; 256],
    };
    for n in [3, 4] {
        let tabs = c.cluster(n, false);
        assert_eq!(tabs.len(), n);
        // The distribution of the blocks that take each table, and the table of each.
        let (mut of, mut tab) = (vec![None; n], [None; 3]);
        for (i, u) in us.iter().enumerate() {
            let (mut best, mut j) = (u.start(false), None);
            for (k, t) in tabs.iter().enumerate() {
                if let Some(s) = u.cost(LITS, t, best, &mut c.sc) {
                    (best, j) = (s, Some(k));
                }
            }
            let j = j.unwrap_or_else(|| panic!("{n} tables: unit {i} takes none"));
            assert!(
                of[j].is_none_or(|d| d == dist[i]),
                "{n} tables: table {j} mixes"
            );
            assert!(
                n == 4 || tab[dist[i]].is_none_or(|t| t == j),
                "unit {i} takes table {j}"
            );
            (of[j], tab[dist[i]]) = (Some(dist[i]), Some(j));
        }
    }
}

/// Go `TestDictTablesSample`: the sample keeps at most its maximum of units, spread evenly, in
/// order.
#[test]
fn sample() {
    let mut s = Sample::new(8);
    for i in (0..100).step_by(4) {
        let ents: Vec<TableEnt> = (i..i + 4)
            .map(|j| {
                let mut h = vec![0; 2 * CODE_BYTES[TOK]];
                h[j] = 40;
                TableEnt {
                    layout: TOK,
                    mode: 0,
                    size: 0,
                    h,
                    fast_code: 0,
                    table_bits: 0,
                    lit_save: 0,
                }
            })
            .collect();
        s.add(&ents);
    }
    let ss = &s.stream[TOK];
    assert!(
        (4..=8).contains(&ss.units.len()),
        "{} units",
        ss.units.len()
    );
    for (j, u) in ss.units.iter().enumerate() {
        assert_eq!(u.vals[0] as usize, j * ss.stride, "unit {j}");
    }
}

/// Go `TestDictWithTables`: a tables section goes into a dictionary with the other sections, and
/// out again. The comment goes.
#[test]
fn with_and_without() {
    let content: Vec<u8> = (0..4096u32).map(|i| (i * 7 % 251) as u8).collect();
    let ents: [&[u8]; 2] = [b"alpha", b"beta"];
    let d = super::super::phrases::temp(&content, &ents)
        .unwrap()
        .with_comment("c")
        .unwrap();
    let mut tabs: [Vec<Tab>; STREAMS] = Default::default();
    let mut h = [0u64; 256];
    for (v, c) in h.iter_mut().enumerate().take(136) {
        *c = 1 + v as u64 % 5;
    }
    tabs[TOK].push(code(&h).unwrap());
    tabs[LITS].push(class(LITS, LITS, &h));
    tabs[LITS].push(class(LITS, DELTA, &h));
    let sec = section(&tabs);
    let dt = with_tables(&d, Some(&sec)).unwrap();
    assert_eq!(dt.info().tables, [1, 0, 0, 0, 2]);
    assert_eq!((dt.comment(), dt.content().bytes()), ("", &content[..]));
    assert_eq!(dt.info().phrase_entries, Some(2));
    crate::reference::parse_dict(dt.as_bytes()).unwrap();
    let back = with_tables(&dt, None).unwrap();
    assert_eq!(back.as_bytes(), d.bare());
    assert_eq!(back.id(), d.id());
}

/// Go `TestDictTablesModel`: the model of put gives the size that put wrote for the first stream
/// of each kind of a block, before a new table becomes the current one, at every SIMD level with
/// the tables built for it, and some streams take dictionary tables.
#[test]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn model() {
    use super::super::tests::records;
    let d = Dict::from_content(&records(1, 32 << 10), None).unwrap();
    let small = cfg!(debug_assertions);
    let (n, size) = if small { (20, 8 << 10) } else { (40, 16 << 10) };
    let train: Vec<Vec<u8>> = (0..n).map(|i| records(100 + i as u64, size)).collect();
    let train: Vec<&[u8]> = train.iter().map(|t| &t[..]).collect();
    let test: Vec<Vec<u8>> = (0..4).map(|i| records(200 + i, size << (2 * i))).collect();
    let mut sc = [0; 256];
    for level in [
        Level::SuperFastSimd,
        Level::FastestSimd,
        Level::BalancedSimd,
        Level::SmallestSimd,
        Level::UltraSimd,
        Level::FastestSimdDelta,
    ] {
        let cut = n * 4 / 5;
        let (train, check) = (Blocks::Mem(&train[..cut]), Blocks::Mem(&train[cut..]));
        let (section, _) = build_tables(&d, &train, &check, level, 0, 2).unwrap();
        let dt = with_tables(&d, section.as_deref()).unwrap();
        // The tables of the dictionary, as the builder holds them.
        let tabs: [Vec<Tab>; STREAMS] = std::array::from_fn(|k| {
            dt.tables()
                .map_or(&[][..], |t| t.stream(k))
                .iter()
                .map(|t| Tab {
                    mode: CODE_LENS,
                    lens: *t.lens(),
                    b: Vec::new(),
                    t: t.clone(),
                })
                .collect()
        });
        let (mut checked, mut dicts) = (0, 0);
        for src in &test {
            let mut rec = Record {
                tables: true,
                ..Record::default()
            };
            encode_rec(Some(&dt), &mut Vec::new(), src, level, &mut rec).unwrap();
            let mut have = [false; STREAMS];
            for e in &rec.streams {
                let k = e.layout.min(LITS);
                if !have[k] {
                    // put takes the first dictionary table with the least estimate, or another
                    // choice.
                    let u = Unit::new(k, e);
                    let mut best: Option<(usize, &Tab)> = None;
                    for t in &tabs[k] {
                        if let Some(x) = u.est(t)
                            && best.is_none_or(|b| x < b.0)
                        {
                            best = Some((x, t));
                        }
                    }
                    let p = u.pick(best.map(|b| b.0));
                    let dict = match (p, best) {
                        (Pick::Dict, Some((_, t))) => u.coded(k, t, &mut sc),
                        _ => 0,
                    };
                    assert_eq!(
                        u.size(p, dict),
                        e.size,
                        "{level:?} stream {}: mode {}",
                        e.layout,
                        e.mode
                    );
                    checked += 1;
                }
                // A new table becomes the current one.
                have[k] |= e.mode >= CODE_LENS && picked(k, e.mode).is_none();
                if picked(k, e.mode).is_some() {
                    dicts += 1;
                }
            }
        }
        assert!(
            checked > 0 && dicts > 0,
            "{level:?}: {checked} checked, {dicts} took dictionary tables"
        );
    }
}
