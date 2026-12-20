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

//! Go's tests of the phrase book helpers (`dict_test.go`). `tests/dict_build.rs` checks the phrase
//! books against Go's.

use super::*;

/// Go `TestDictBuildByShare`.
#[test]
fn share() {
    let cases: &[(&[u64], u64, &[usize])] = &[
        (&[100, 50, 9, 1, 0], 100000, &[0, 1]),
        (&[100, 50, 9, 1, 0], 56250, &[0, 1, 2]),
        (&[100, 50, 9, 1, 0], 56251, &[0, 1]),
        (&[100, 50, 9, 1, 0], 1, &[0, 1, 2, 3]),
        (&[0, 5, 0, 5], 500000, &[1, 3]),
        (&[0, 0], 1000, &[]),
        (&[3, 2, 1], 1000000, &[]),
        (&[0, 7, 0], 1000000, &[1]),
        (&[1 << 40, 1], 1, &[0]),
        (&[1 << 40, 1 << 21], 1, &[0, 1]),
        (&[999999, 1], 1, &[0, 1]),
        (&[999999, 1], 2, &[0]),
        (&[1000, 1000, 1000, 1], 333000, &[0, 1, 2]),
    ];
    for &(uses, share, want) in cases {
        assert_eq!(by_share(uses, share), want, "{uses:?} {share}");
    }
}

/// Go `TestDictBuildBySize`: the most valuable entries that fit, the most that do.
#[test]
fn size() {
    let mut rng = Pcg::new(3, 3);
    let ents: Vec<Vec<u8>> = (0..200)
        .map(|_| {
            let n = MIN_ENTRY + (rng.uint64() % (MAX_ENTRY - MIN_ENTRY + 1) as u64) as usize;
            (0..n).map(|_| rng.uint64() as u8).collect()
        })
        .collect();
    let ents: Vec<&[u8]> = ents.iter().map(|e| &e[..]).collect();
    let uses: Vec<u64> = (0..200).map(|_| 1 + rng.uint64() % 50).collect();
    let mut order: Vec<usize> = (0..ents.len()).collect();
    order.sort_by(|&x, &y| {
        let vx = uses[x] as f64 / (ents[x].len() + 1) as f64;
        let vy = uses[y] as f64 / (ents[y].len() + 1) as f64;
        vy.total_cmp(&vx)
            .then(uses[y].cmp(&uses[x]))
            .then(ents[x].cmp(ents[y]))
    });
    let first = |n: usize| {
        let mut f = order[..n].to_vec();
        f.sort_unstable();
        f
    };
    // The size of the uncompressed phrase book, which grows with each entry.
    let raw = |e: &[&[u8]]| book_bytes(e).len();
    for limit in [0, 2, 70, 1000, 5000, 1 << 20] {
        let keep = by_size(&ents, &uses, limit, raw);
        let n = keep.len();
        assert_eq!(keep, first(n), "limit {limit}");
        assert!(n == 0 || raw(&pick(&ents, &keep)) <= limit, "limit {limit}");
        assert!(n == ents.len() || raw(&pick(&ents, &first(n + 1))) > limit);
        assert!(limit != 1 << 20 || n == ents.len());
        assert!(limit != 1000 || n > 0);
    }
}

/// Go `TestDictBuildLayout`.
#[test]
fn classes() {
    for (i, want) in [
        (0, 1),
        (1, 3),
        (2, 3),
        (3, 7),
        (6, 7),
        (7, 15),
        (32766, 32767),
        (32767, 65535),
        (65534, 65535),
    ] {
        assert_eq!(class_end(i, true), want, "SIMD {i}");
    }
    for (i, want) in [
        (0, 64),
        (63, 64),
        (64, 256),
        (255, 256),
        (256, 1 << 14),
        (16383, 1 << 14),
        (16384, MAX_ENTRIES),
        (65534, MAX_ENTRIES),
    ] {
        assert_eq!(class_end(i, false), want, "classic {i}");
    }
    let mut rng = Pcg::new(4, 4);
    let ents: Vec<Vec<u8>> = (0..300)
        .map(|_| format!("{:x}", rng.uint64() as u32).into_bytes())
        .collect();
    let ents: Vec<&[u8]> = ents.iter().map(|e| &e[..]).collect();
    for level in [Level::Smallest, Level::SmallestSimd] {
        let out = layout(&ents, level, ents.len());
        let mut lo = 0;
        while lo < out.len() {
            let hi = class_end(lo, level.is_simd()).min(out.len());
            let mut want = ents[lo..hi].to_vec();
            want.sort_unstable();
            assert_eq!(out[lo..hi], want, "{level:?} {lo}-{hi}");
            lo = hi;
        }
    }
}

/// Go `TestDictBuildUsesEntries`: the levels from Fastest up write blocks of type 5, or of type 4
/// at the SIMD levels.
#[test]
fn levels_use_entries() {
    for level in [
        Level::SuperFast,
        Level::Fastest,
        Level::Balanced,
        Level::Smallest,
        Level::Ultra,
        Level::SuperFastSimd,
        Level::FastestSimd,
        Level::BalancedSimd,
        Level::SmallestSimd,
        Level::UltraSimd,
    ] {
        assert_eq!(
            uses_entries(level).unwrap(),
            level != Level::SuperFast,
            "{level:?}"
        );
    }
}

/// The default keeps no entries unless they save the minimum gain of the level, and else the
/// fewest within its tolerance of the least size (Go `phraseChoice`).
#[test]
fn choices() {
    // Smallest keeps the least size, at any gain.
    assert_eq!(choice(&[1000, 999, 990, 995], Level::Smallest), 2);
    assert_eq!(choice(&[1000, 1000, 1001], Level::Smallest), 0);
    // Balanced: within 0.5% of the least, saving at least 0.3%.
    assert_eq!(choice(&[100000, 99000, 98600, 98500], Level::Balanced), 2);
    assert_eq!(choice(&[100000, 99800, 99750], Level::Balanced), 0);
    // Fastest needs 1.5%.
    assert_eq!(choice(&[100000, 99000, 98600], Level::Fastest), 0);
    assert_eq!(choice(&[100000, 98400, 98300], Level::Fastest), 1);
}

/// With `phrases_any_level`, a level keeps the phrase book that it builds without it, with a share
/// and a size limit too, and more entries follow. The level's entries keep their numbers, which
/// give them the slots of the phrase tables that trim measured, so the test samples get no larger
/// (minio/minlz#144). Go `TestDictBuildPhrasesAnyLevel`, on the samples of #144.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
fn any_level() {
    let samples: Vec<Vec<u8>> = (0..256)
        .map(|i| super::super::tests::records(100 + i, 4 << 10))
        .collect();
    let entries = |d: &Dict| -> Vec<Vec<u8>> {
        d.phrases().map_or_else(Vec::new, |p| {
            (0..p.count()).map(|i| p.entry(i as u16).to_vec()).collect()
        })
    };
    // The size that the limit applies to. The entries are laid out already.
    let small =
        |e: &[Vec<u8>]| section(&e.iter().map(|e| &e[..]).collect::<Vec<_>>(), store_small).len();
    for level in [Level::Balanced, Level::BalancedSimd] {
        let b = DictBuilder::new(&[level])
            .max_content_size(16 << 10)
            .effort(1)
            .max_tables(0);
        let build = |b: DictBuilder| b.build(&samples).unwrap().remove(0);
        // The size limit leaves room for some of the others.
        let limit = small(&entries(
            &build(b.clone().max_phrase_book_size(1 << 20)).dict,
        )) + 300;
        for (name, b) in [
            ("default", b.clone()),
            ("share", b.clone().min_phrase_share(0.002)),
            ("size", b.clone().max_phrase_book_size(limit)),
        ] {
            let own = build(b.clone());
            let any = build(b.phrases_any_level(true));
            let (o, a) = (entries(&own.dict), entries(&any.dict));
            let at = format!(
                "{name}, {level:?}: {} entries, with the others {}",
                o.len(),
                a.len()
            );
            assert!(!o.is_empty() && a.len() > o.len(), "{at}");
            assert!(a[..o.len()] == o, "{at}: the level's entries come first");
            assert!(
                any.size_phrases <= own.size_phrases,
                "{at}: test samples {} -> {} bytes",
                own.size_phrases,
                any.size_phrases
            );
            assert!(
                name != "size" || small(&a) <= limit,
                "{at}: {} bytes, limit {limit}",
                small(&a)
            );
        }
    }
}
