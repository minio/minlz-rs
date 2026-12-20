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

//! Port of Go's `TestSIMDDecodeAllocs` (`decode-simd_test.go`): after warmup, decoding SIMD
//! blocks does not allocate, nor does decoding them with their hash, which streams do. A
//! counting global allocator needs its own test binary. Go builds its block with the test
//! builder; Go encoder fixtures with coded and class tables, delta literals, several chunks and
//! literal blocks stand in for it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::io::{Cursor, Read, Write};

use minlz::stream::{Reader, WriterBuilder};
use minlz::{Dict, Level};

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

fn fixture(name: &str) -> Vec<u8> {
    unzip::simd_fixtures()
        .into_iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("{name}: no such fixture"))
        .1
}

#[test]
fn simd_decode_allocs() {
    let blocks: Vec<Vec<u8>> = [
        "mixed-1126400.L262.mzb",
        "sparse-1048576.L5.mzb",
        "sawyer-65536.L7.mzb",
        "textlike-4096.L260.mzb",
    ]
    .into_iter()
    .map(fixture)
    .collect();
    let mut dst = Vec::with_capacity(minlz::MAX_BLOCK_SIZE);
    let mut run = || {
        for b in &blocks {
            minlz::decode(&mut dst, b).unwrap();
        }
    };
    // The best tier, then the lower ones, as Go's simdTiers.
    for mask in [
        0,
        minlz::cpu::AVX512,
        minlz::cpu::AVX512 | minlz::cpu::AVX2 | minlz::cpu::NEON,
    ] {
        minlz::cpu::disable(mask);
        run(); // warm up
        let before = ALLOCS.with(Cell::get);
        for _ in 0..20 {
            run();
        }
        let n = ALLOCS.with(Cell::get) - before;
        minlz::cpu::enable_all();
        assert_eq!(n, 0, "tiers without {mask:#x}: {n} allocs in 20 runs");
    }
    // The counter works.
    let before = ALLOCS.with(Cell::get);
    drop(std::hint::black_box(vec![0u8; 100]));
    assert!(ALLOCS.with(Cell::get) > before);
}

/// Go's `TestDictDecodeAllocs`: after warmup, `Dict::decode` of blocks of types 2 and 4 does not
/// allocate, in place or after the content. The SIMD blocks of the Go fixtures stand in for Go's
/// built block. In turn with several dictionaries, small blocks with a large content decode in
/// place, and the others after the content in the scratch buffer, which holds the content of
/// another dictionary each time.
#[test]
fn dict_decode_allocs() {
    let files: HashMap<String, Vec<u8>> = unzip::dict_fixtures().into_iter().collect();
    let manifest = std::str::from_utf8(&files["manifest.txt"]).unwrap();
    let mut blocks = Vec::new();
    for l in manifest.lines().filter(|l| l.starts_with("block ")) {
        let f: Vec<&str> = l.split_whitespace().collect();
        let block = &files[f[5]];
        // The 4th byte of the header varint holds bits 21-27: the type << 3 and size >> 21.
        if ["c64k", "c128k", "S6", "phrases", "L6"].contains(&f[1])
            && matches!(block.get(4).map(|b| b >> 3), Some(2 | 4))
        {
            let d = Dict::parse(&files[&format!("dicts/{}.mzd", f[1])]).unwrap();
            blocks.push((d, block));
        }
    }
    assert!(blocks.len() > 50, "{} blocks", blocks.len());
    let mut dst = Vec::with_capacity(minlz::MAX_BLOCK_SIZE);
    let mut run = || {
        for (d, b) in &blocks {
            d.decode(&mut dst, b).unwrap();
        }
    };
    for mask in [
        0,
        minlz::cpu::AVX512,
        minlz::cpu::AVX512 | minlz::cpu::AVX2 | minlz::cpu::NEON,
    ] {
        minlz::cpu::disable(mask);
        run(); // warm up
        let before = ALLOCS.with(Cell::get);
        for _ in 0..20 {
            run();
        }
        let n = ALLOCS.with(Cell::get) - before;
        minlz::cpu::enable_all();
        assert_eq!(n, 0, "tiers without {mask:#x}: {n} allocs in 20 runs");
    }
}

/// Go checks `decodeSIMDHash`, which the stream reader decodes SIMD chunks with, directly; here a
/// reader reset to a stream of SIMD chunks decodes it.
#[test]
fn simd_stream_decode_allocs() {
    let mut data = Vec::new();
    minlz::decode(&mut data, &fixture("mixed-1126400.L262.mzb")).unwrap();
    let mut w = WriterBuilder::new()
        .level(Level::FastestSimdDelta)
        .block_size(64 << 10)
        .build(Vec::new())
        .unwrap();
    w.write_all(&data).unwrap();
    let stream = w.finish().unwrap();
    let (mut c, mut simd_chunks) = (&stream[..], 0);
    while !c.is_empty() {
        simd_chunks += usize::from(c[0] == 0x10);
        c = &c[4 + (c[1] as usize | (c[2] as usize) << 8 | (c[3] as usize) << 16)..];
    }
    assert!(simd_chunks > 10, "{simd_chunks} SIMD chunks");
    let mut out = vec![0; data.len()];
    let mut r = Reader::new(Cursor::new(&stream[..]));
    let mut run = || {
        r.reset(Cursor::new(&stream[..]));
        r.read_exact(&mut out).unwrap();
        assert_eq!(r.read(&mut [0; 1]).unwrap(), 0);
    };
    run(); // warm up
    let before = ALLOCS.with(Cell::get);
    for _ in 0..20 {
        run();
    }
    let n = ALLOCS.with(Cell::get) - before;
    assert_eq!(n, 0, "{n} allocs in 20 stream decodes");
    assert!(out == data);
}

/// Go's `TestReaderDecodedBufferReuse` (minio/minlz#122, #124): a reader reset to concatenated
/// streams of 0x02 chunks reads them without allocating, also through its buffer, as reads
/// smaller than a block take them.
#[test]
fn stream_reset_concat_allocs() {
    let small = b"reused decoded buffer ".repeat(400);
    let mut w = WriterBuilder::new()
        .block_size(64 << 10)
        .build(Vec::new())
        .unwrap();
    w.write_all(&small).unwrap();
    let stream = w.finish().unwrap();
    assert_eq!(stream[10], 0x02, "the block is in a 0x02 chunk");
    let (concat, want) = ([&stream[..], &stream].concat(), small.repeat(2));
    let mut dst = vec![0; want.len()];
    let mut r = Reader::new(Cursor::new(&concat[..]));
    for piece in [want.len(), 1000] {
        let mut run = |n: usize| {
            r.reset(Cursor::new(&concat[..concat.len() * n / want.len()]));
            for p in dst[..n].chunks_mut(piece) {
                r.read_exact(p).unwrap();
            }
            assert_eq!(r.read(&mut dst[..1]).unwrap(), 0);
        };
        run(small.len()); // warm up, with one stream
        let before = ALLOCS.with(Cell::get);
        for _ in 0..5 {
            run(want.len());
        }
        let n = ALLOCS.with(Cell::get) - before;
        assert_eq!(n, 0, "reads of {piece} bytes: {n} allocs in 5 runs");
        assert!(dst == want, "reads of {piece} bytes");
    }
}
