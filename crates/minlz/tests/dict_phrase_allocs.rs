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

//! After warmup, encoding with the phrase books of Go's dictionaries in `tests/fixtures/dict.zip`
//! must not allocate. Not in `encode_allocs.rs`, which the package ships without the fixtures. A
//! counting global allocator needs its own test binary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use minlz::{Dict, Level};

#[allow(dead_code)]
#[path = "../src/unzip.rs"]
mod unzip;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

/// Counts the allocations of the current thread.
struct Counting;

fn count() {
    let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
}

// SAFETY: forwards to the system allocator; counting does not allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller upholds the GlobalAlloc contract.
        unsafe { System.alloc(l) }
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        count();
        // SAFETY: as for alloc.
        unsafe { System.alloc_zeroed(l) }
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        count();
        // SAFETY: as for alloc.
        unsafe { System.realloc(p, l, n) }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: as for alloc.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn check_allocs(what: &str, mut f: impl FnMut()) {
    f(); // warm up
    let before = ALLOCS.with(Cell::get);
    for _ in 0..5 {
        f();
    }
    let n = ALLOCS.with(Cell::get) - before;
    assert_eq!(n, 0, "{what}: {n} allocs in 5 runs");
}

/// The dictionary `name` of `tests/fixtures/dict.zip`, and the records it was built for.
fn fixture_dict(name: &str) -> (Dict, Vec<u8>) {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dict.zip");
    let files = unzip::unzip(&std::fs::read(p).unwrap());
    let file = |n: &str| files.iter().find(|f| f.0 == n).unwrap().1.clone();
    let d = Dict::parse(&file(&format!("dicts/{name}.mzd"))).unwrap();
    (d, file("inputs/stream"))
}

/// Blocks of types 5 and 4, also without content, take the indexes of the phrase book, built at
/// first use, and the tables and buffers of the dictionary from pools: at the classic levels with
/// a book built for them, at the SIMD levels with books built for them, one with dictionary
/// tables, and at every level with the book without content.
#[test]
fn dict_phrase_encode_allocs() {
    let mut dst = Vec::new();
    let classic = [-1, 1, 2, 3, 8];
    let simd = [4, 5, 6, 7, 9, 260, 261, 262];
    let all: Vec<i32> = classic.into_iter().chain(simd).collect();
    for (name, levels) in [
        ("L2", &classic[..]),
        ("L6", &simd),
        ("S6", &simd),
        ("phrases", &all),
    ] {
        let (d, recs) = fixture_dict(name);
        for n in [100, 64 << 10] {
            for &level in levels {
                let level = Level::try_from(level).unwrap();
                check_allocs(&format!("{name}, {n} bytes, level {level:?}"), || {
                    d.encode(&mut dst, &recs[..n], level, None).unwrap();
                });
            }
        }
    }
}
