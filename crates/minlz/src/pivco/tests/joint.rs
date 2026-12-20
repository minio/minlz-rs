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

//! Port of Go's `joint_test.go`, with FuzzShape over its seeds and seeded mutations of them.
//! TestJointGolden is in golden.rs, TestShapeAllocs in `tests/pivco_allocs.rs`.

use super::fuzz::mutate;
use super::huffman::lens_test_hists;
use crate::pivco::joint::shape_cost;
use crate::pivco::kernel::{KIND_BOTH, KIND_FLAT, KIND_LEAF_LEFT};
use crate::pivco::testutil::*;
use crate::pivco::{MAX_BLOCK_SIZE, MAX_CODE_LEN, Shaper, Table, build_lengths};

const GAMMA: u64 = 170;

/// Returns histograms of sampled blocks: sigma 2..256 symbols in [lo,hi) with skewed weights,
/// all used, totals up to MAX_BLOCK_SIZE.
fn block_hists(seed: u64, lo: usize, hi: usize) -> Vec<[u64; 256]> {
    let mut r = Xorshift64(seed);
    let mut out = Vec::new();
    for sigma in 2..=hi - lo {
        for total in [sigma, 1000, 16384, MAX_BLOCK_SIZE] {
            if total < sigma {
                continue;
            }
            let p = r.perm();
            let syms: Vec<u8> = p
                .into_iter()
                .filter(|&s| (lo..hi).contains(&usize::from(s)))
                .take(sigma)
                .collect();
            let mut w = [0u64; 256];
            let mode = r.intn(3);
            for (i, &s) in syms.iter().enumerate() {
                w[usize::from(s)] = match mode {
                    0 => 1 + 1_000_000 / (i as u64 + 1),
                    1 => 1 + 1_000_000 / ((i as u64 + 1) * (i as u64 + 1)),
                    _ => 1 + (1_000_000_000u64 >> (i / 4)),
                };
            }
            let mut h = [0u64; 256];
            for c in sample(&w, total - sigma, r.next()) {
                h[usize::from(c)] += 1;
            }
            for &s in &syms {
                h[usize::from(s)] += 1;
            }
            out.push(h);
        }
    }
    out
}

fn shape_test_hists() -> Vec<[u64; 256]> {
    let mut out: Vec<[u64; 256]> = TEST_DISTS.iter().map(|n| dist_of(n)).collect();
    out.extend((0..300).map(|seed| rhist(seed + 1)));
    out.extend(lens_test_hists());
    out.extend(block_hists(1, 0, 256));
    out
}

/// shape_cost's decode time read off the schedule Table::build made: a merge costs the symbols
/// passing through it, a record GAMMA.
fn sched_time(tb: &Table, h: &[u64; 256]) -> u64 {
    let mut cum = [0u64; 257];
    for (s, &f) in h.iter().enumerate() {
        if tb.lens[s] != 0 {
            cum[usize::from(tb.s2r[s]) + 1] += f.min(u32::MAX.into());
        }
    }
    for r in 0..256 {
        cum[r + 1] += cum[r];
    }
    fn walk(tb: &Table, cum: &[u64; 257], rec: usize, lo: usize, hi: usize) -> u64 {
        let r = tb.sched[rec];
        match r.kind() {
            KIND_FLAT | KIND_BOTH => 0,
            KIND_LEAF_LEFT => cum[hi] - cum[lo] + walk(tb, cum, rec + 1, lo + 1, hi),
            _ => {
                let mid = usize::from(r.param) + 1;
                cum[hi] - cum[lo]
                    + walk(tb, cum, rec + 1, lo, mid)
                    + walk(tb, cum, rec + usize::from(r.right), mid, hi)
            }
        }
    }
    walk(tb, &cum, 0, 0, usize::from(tb.nranks)) + GAMMA * u64::from(tb.nsched)
}

/// Returns the saturated coded bits of lens and its decode time, checking shape_cost against
/// the schedule.
fn shape_model(h: &[u64; 256], lens: &[u8; 256]) -> (u64, u64) {
    let mut cnt = [0u16; MAX_CODE_LEN + 1];
    let mut nbits = 0;
    for (&f, &l) in h.iter().zip(lens) {
        cnt[usize::from(l)] += 1;
        nbits += f.min(u32::MAX.into()) * u64::from(l);
    }
    let time = sched_time(&must_table(lens), h);
    let (_, got) = shape_cost(h, lens, &cnt);
    assert_eq!(got, time, "shape_cost time, schedule");
    (nbits, time)
}

/// Runs shape on the build_lengths lengths of h and checks its contract.
fn check_shape(s: &mut Shaper, h: &[u64; 256], lo: usize, hi: usize) -> ([u8; 256], bool) {
    let mut base = [0u8; 256];
    if !build_lengths(h, &mut base) {
        return (base, false);
    }
    let mut lens = base;
    let changed = s.shape(h, &mut lens, lo, hi);
    assert_ne!(changed, lens == base, "changed {changed}, lens equal");
    if !changed {
        return (lens, false);
    }
    let mut ghosts = 0;
    for (i, &l) in lens.iter().enumerate() {
        assert!(h[i] == 0 || l != 0, "sym {i}: count {} lost its code", h[i]);
        if h[i] == 0 && l != 0 {
            assert!((lo..hi).contains(&i), "ghost {i} outside [{lo},{hi})");
            ghosts += 1;
        }
    }
    assert!(ghosts <= 3, "{ghosts} ghosts");
    let (bb, tb) = shape_model(h, &base);
    let (bc, tc) = shape_model(h, &lens);
    assert!(
        bc as f64 <= 1.015 * bb as f64 && tc as f64 <= 0.9 * tb as f64,
        "bits {bb} -> {bc}, time {tb} -> {tc}"
    );
    (lens, true)
}

#[test]
#[cfg_attr(miri, ignore)] // slow under Miri
fn shape_invariants() {
    let mut s = Shaper::default();
    let hs = shape_test_hists();
    let n = hs
        .iter()
        .filter(|h| check_shape(&mut s, h, 0, 256).1)
        .count();
    assert!(n > 0, "none of {} reshaped", hs.len());
}

#[test]
#[cfg_attr(miri, ignore)] // slow under Miri
fn shape_ranges() {
    let mut s = Shaper::default();
    for (lo, hi) in [(1, 34), (1, 176), (0, 136)] {
        for h in block_hists(hi as u64, lo, hi) {
            check_shape(&mut s, &h, lo, hi);
        }
    }
    // 175 symbols need a ghost, and [1,176) has none left.
    let mut n = 0;
    for h in block_hists(5, 1, 176) {
        if h[0] != 0 || h[176] != 0 || h.iter().filter(|&&v| v != 0).count() != 175 {
            continue;
        }
        assert!(
            !check_shape(&mut s, &h, 1, 176).1,
            "reshaped without a ghost"
        );
        let (l, c) = check_shape(&mut s, &h, 1, 177);
        if c {
            assert_ne!(l[176], 0, "no ghost");
            n += 1;
        }
    }
    assert!(n > 0, "no 175-symbol histogram reshaped");
}

fn poison_shaper(s: &mut Shaper, r: &mut Xorshift64) {
    for x in &mut s.leaves {
        (x.freq, x.sym) = (r.next(), r.next() as u8);
    }
    for x in &mut s.p {
        *x = f64::from_bits(r.next());
    }
    for x in s.dpt.as_flattened_mut().as_flattened_mut() {
        *x = f32::from_bits(r.next() as u32);
    }
    for x in &mut s.dp0 {
        *x = f32::from_bits(r.next() as u32);
    }
    for (i, x) in s.cost.iter_mut().enumerate() {
        *x = f32::NAN;
        if i % 3 == 0 {
            *x = f32::from_bits(r.next() as u32);
        }
    }
    for x in s.arch.as_flattened_mut() {
        *x = r.next() as u16;
    }
}

/// Stale scratch never changes a result.
#[test]
#[cfg_attr(miri, ignore)] // slow under Miri
fn shape_scratch() {
    let (mut reused, mut poisoned) = (Shaper::default(), Shaper::default());
    let mut r = Xorshift64(3);
    for (i, h) in shape_test_hists().iter().enumerate() {
        let mut want = [0u8; 256];
        if !build_lengths(h, &mut want) {
            continue;
        }
        let (mut got1, mut got2) = (want, want);
        Shaper::default().shape(h, &mut want, 0, 256);
        reused.shape(h, &mut got1, 0, 256);
        poison_shaper(&mut poisoned, &mut r);
        poisoned.shape(h, &mut got2, 0, 256);
        assert!(
            got1 == want && got2 == want,
            "hist {i}: reused {}, poisoned {}",
            got1 == want,
            got2 == want
        );
    }
}

/// Go FuzzShape: data[0] picks the symbol range, then (symbol, count) byte pairs; symbols wrap
/// into the range, and a count byte c adds (c&31+1)<<(c>>5).
fn fuzz_shape(s: &mut Shaper, data: &[u8]) {
    const RANGES: [(usize, usize); 4] = [(0, 256), (1, 34), (1, 176), (0, 136)];
    let Some((&r, pairs)) = data.split_first() else {
        return;
    };
    let (lo, hi) = RANGES[usize::from(r & 3)];
    let mut h = [0u64; 256];
    for &[s, c] in pairs.as_chunks::<2>().0 {
        h[lo + usize::from(s) % (hi - lo)] += u64::from((c & 31) + 1) << (c >> 5);
    }
    let (lens, _) = check_shape(s, &h, lo, hi);
    assert!(check_shape(s, &h, lo, hi).0 == lens, "not deterministic");
}

#[test]
#[cfg_attr(miri, ignore)] // slow under Miri
fn fuzz_shape_seeded() {
    let mut s = Shaper::default();
    let mut x = Xorshift64(0x5A4E);
    for (i, name) in ["english", "zipfian", "odd_sigma", "proba14", "sym0_255"]
        .iter()
        .enumerate()
    {
        let mut d = vec![i as u8];
        for (sym, &v) in dist_of(name).iter().enumerate() {
            let mut v = v;
            while v > 0 {
                d.extend([sym as u8, v.min(31) as u8]);
                v >>= 2;
            }
        }
        fuzz_shape(&mut s, &d);
        for _ in 0..50 {
            fuzz_shape(&mut s, &mutate(&mut x, &d, 0));
        }
    }
}
