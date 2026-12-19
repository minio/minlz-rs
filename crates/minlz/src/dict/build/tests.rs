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

//! Go's builder tests (`dict_test.go`) that need no dictionary tables. `tests/dict_build.rs`
//! checks the dictionaries against Go's.

use std::cell::Cell;
use std::io;

use super::samples::{self, PIECE_MIN, Piece, ReadAt};
use super::{DictBuild, DictBuilder, ID_SIZE, MAX_BLOCK_SIZE, cover, parallel, store_smallest};
use crate::pcg::Pcg;
use crate::{Dict, Level, reference};

/// Returns n bytes of JSON lines of seed, with words of a small vocabulary between their fields
/// (Go `testDictRecords`).
pub(super) fn records(seed: u64, n: usize) -> Vec<u8> {
    let words = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
        "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    ];
    let mut rng = Pcg::new(seed, 7);
    let mut b = String::new();
    while b.len() < n {
        let mut w = || words[(rng.uint64() % words.len() as u64) as usize];
        let (u1, u2, t1, t2) = (w(), w(), w(), w());
        let (id, score, key) = (
            rng.uint64() % 1_000_000,
            rng.uint64() % 1000,
            rng.uint64() as u32,
        );
        b += &format!(
            "{{\"id\":{id},\"user\":\"{u1}_{u2}\",\"tags\":[\"{t1}\",\"{t2}\"],\"score\":{score},\"key\":\"{key:x}\"}}\n"
        );
    }
    b.truncate(n);
    b.into_bytes()
}

/// Returns n samples of records of `size` bytes each.
fn record_samples(n: usize, size: usize) -> Vec<Vec<u8>> {
    (0..n).map(|i| records(100 + i as u64, size)).collect()
}

/// Encodes src at level with d, and checks that it decodes, also with the reference decoder.
fn round_trip(d: &Dict, src: &[u8], level: Level) -> usize {
    let mut blk = Vec::new();
    d.encode(&mut blk, src, level, None).unwrap();
    let mut out = Vec::new();
    d.decode(&mut out, &blk).unwrap();
    assert_eq!(out, src, "{level:?}");
    let rd = reference::parse_dict(d.as_bytes()).unwrap();
    assert_eq!(
        reference::decode_block_dict(&blk, Some(&rd)).unwrap(),
        src,
        "{level:?}"
    );
    blk.len()
}

/// Checks builds, which were built for levels, with test the test samples (Go `testDictBuilds`):
/// the dictionaries parse, also with the reference, have the parts that the builds report, and
/// phrase books only at the levels that take them, and tables only at the SIMD levels. The test
/// samples encode to `size` with them, and round-trip.
fn check_builds(builds: &[DictBuild], levels: &[Level], test: &[&[u8]]) {
    assert_eq!(builds.len(), levels.len());
    let mut tables = 0;
    for (r, &level) in builds.iter().zip(levels) {
        let d = Dict::parse(r.dict.as_bytes()).unwrap();
        assert_eq!(d.id(), r.dict.id());
        reference::parse_dict(r.dict.as_bytes()).unwrap();
        let info = r.dict.info();
        assert_eq!(r.level, level);
        assert_eq!(r.test_samples, test.len());
        assert_eq!(r.test_bytes, samples::bytes(test));
        assert!(r.train_samples >= r.test_samples);
        let parts = ID_SIZE + 1 + r.stored_tables + r.stored_phrases + r.stored_content;
        assert_eq!(r.dict.as_bytes().len(), parts, "{level:?}");
        assert_eq!(info.repeat_position, None);
        let n: usize = info.tables.iter().sum();
        tables += n;
        assert_eq!(r.stored_tables > 0, n > 0, "{level:?}");
        assert!(n == 0 || level.is_simd(), "{level:?}");
        assert_eq!(
            r.stored_phrases > 0,
            info.phrase_entries.is_some(),
            "{level:?}"
        );
        let entries = level != Level::SuperFast;
        assert!(entries || info.phrase_entries.is_none(), "{level:?}");
        assert!(n > 0 || r.size == r.size_phrases, "{level:?}");
        assert!(
            r.size <= r.size_phrases
                && r.size_phrases <= r.size_content
                && r.size_content < r.size_without,
            "{level:?}: without {}, content {}, phrases {}, size {}",
            r.size_without,
            r.size_content,
            r.size_phrases,
            r.size
        );
        let size: usize = test.iter().map(|t| round_trip(&r.dict, t, level)).sum();
        assert_eq!(size as u64, r.size, "{level:?}");
    }
    assert!(
        tables > 0 || !levels.iter().any(|l| l.is_simd()),
        "no tables"
    );
}

/// Reports whether a and b have the same dictionaries and sizes.
fn same(a: &[DictBuild], b: &[DictBuild]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.dict.as_bytes(), b.dict.as_bytes(), "{:?}", a.level);
        assert_eq!(
            (a.size_without, a.size_content, a.size),
            (b.size_without, b.size_content, b.size)
        );
    }
}

/// The test samples of the samples ss of a build within memory.
fn test_of<'a>(ss: &[&'a [u8]], memory: u64) -> Vec<&'a [u8]> {
    let s = samples::test_last(samples::spread(ss, memory));
    s[s.len() * 3 / 4..].to_vec()
}

fn err_text<T>(r: io::Result<T>) -> String {
    match r {
        Ok(_) => "no error".into(),
        Err(e) => {
            assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{e}");
            e.to_string()
        }
    }
}

/// Go `TestDictBuildOptions`: options out of range fail every build, and builds at the ends of the
/// ranges work.
#[test]
fn options() {
    let recs: Vec<Vec<u8>> = (0..60).map(|i| records(9 + i, 150)).collect();
    let stream = recs.concat();
    let small = DictBuilder::new(&[Level::Fastest]).max_content_size(256);
    let max = super::super::MAX_DICT_CONTENT_SIZE;
    let bad = [
        small.clone().max_content_size(0),
        small.clone().max_content_size(63),
        small.clone().max_content_size(max + 1),
        small.clone().max_phrases(65536),
        small.clone().min_phrase_share(-0.1),
        small.clone().min_phrase_share(1.01),
        small.clone().min_phrase_share(4e-7),
        small.clone().min_phrase_share(0.999_999_9e-6),
        small.clone().min_phrase_share(f64::NAN),
        small.clone().max_tables(5),
        small.clone().effort(0),
        small.clone().effort(4),
        small.clone().memory(0),
        DictBuilder::new(&[]).max_content_size(256),
        DictBuilder::new(&[Level::Fastest, Level::Balanced, Level::Fastest]).max_content_size(256),
    ];
    for (i, b) in bad.iter().enumerate() {
        let e = err_text(b.build(&recs));
        assert!(e.starts_with("minlz: "), "option {i}: {e}");
        let e = err_text(b.build_stream(&stream, stream.len() as u64, 1024));
        assert!(e.starts_with("minlz: "), "option {i}, stream: {e}");
    }
    for b in [
        small.clone().max_content_size(max).max_phrases(0),
        small.clone().max_phrases(65535),
        small.clone().min_phrase_share(1e-6),
        small.clone().min_phrase_share(1.0),
        small.clone().max_tables(0),
        small.clone().max_tables(4),
        small.clone().effort(1),
        small.clone().memory(1 << 40),
        small.clone().concurrency(1),
    ] {
        b.validate().unwrap();
    }
    for (name, s) in [
        ("no samples", vec![]),
        ("1 sample", recs[..1].to_vec()),
        (
            "too large",
            vec![recs[0].clone(), vec![0; MAX_BLOCK_SIZE - 255]],
        ),
    ] {
        assert_ne!(err_text(small.build(&s)), "no error", "{name}");
    }
    assert_ne!(
        err_text(small.clone().memory(recs[0].len() as u64).build(&recs)),
        "no error"
    );

    // Of samples of uneven sizes that the even spread takes fewer than 2 of, those that fit are
    // taken in their order.
    let uneven = [
        records(1, 1 << 10),
        records(2, 1 << 10),
        records(3, 8 << 10),
    ];
    let refs: Vec<&[u8]> = uneven.iter().map(|s| &s[..]).collect();
    let got = samples::spread(&refs, 2 << 10);
    assert!(
        got.len() == 2
            && got[0].as_ptr() == refs[0].as_ptr()
            && got[1].as_ptr() == refs[1].as_ptr()
    );
    let builds = small.clone().memory(2 << 10).build(&uneven).unwrap();
    assert_eq!(builds[0].train_samples + builds[0].test_samples, 2);

    let size = stream.len() as u64;
    for (size, block_size) in [
        (size, 256),
        (size, MAX_BLOCK_SIZE + 1),
        (size, size as usize + 256),
    ] {
        assert_ne!(
            err_text(small.build_stream(&stream, size, block_size)),
            "no error"
        );
    }
    // The ends of the ranges: 2 samples, one of the most bytes, and a stream of 2 blocks.
    let none = small.clone().max_phrases(0);
    none.build(&[recs[0].clone(), vec![0; MAX_BLOCK_SIZE - 256]])
        .unwrap();
    none.build_stream(&stream, size, size as usize + 255)
        .unwrap();
    // 2 samples or blocks of n bytes train on n bytes, and need 8.
    for n in [7, 8] {
        let s = &b"abcdefghabcdefgh"[..2 * n];
        let b = DictBuilder::new(&[Level::Fastest]).max_content_size(64);
        for r in [
            b.build(&[&s[..n], &s[n..]]),
            b.build_stream(s, s.len() as u64, 64 + n),
        ] {
            let e = err_text(r);
            assert_eq!(e == "no error", n == 8, "2 samples of {n} bytes: {e}");
        }
    }
    // The smallest content builds dictionaries that blocks round-trip with. Content this small can
    // cost more than it saves, so unlike check_builds, this doesn't require it to gain.
    let samples = record_samples(16, 4 << 10);
    let both = [Level::Fastest, Level::FastestSimd];
    let b = DictBuilder::new(&both).max_content_size(64);
    for builds in [
        b.build(&samples).unwrap(),
        b.build_stream(&stream, size, 1024).unwrap(),
    ] {
        assert_eq!(builds.len(), 2);
        for r in &builds {
            let c = r.dict.content_size();
            assert!(c > 0 && c <= 64, "{:?}: content of {c} bytes", r.level);
            for s in &samples[..4] {
                round_trip(&r.dict, s, r.level);
            }
        }
    }
}

/// Go `TestDictBuildDicts`: builds of samples at efforts 3 and 1, the same at any concurrency, and
/// the memory spreads the samples.
#[test]
fn build_samples() {
    let samples = record_samples(32, 4 << 10);
    let refs: Vec<&[u8]> = samples.iter().map(|s| &s[..]).collect();
    let levels = [Level::Fastest, Level::FastestSimd];
    for effort in [3, 1] {
        let b = DictBuilder::new(&levels)
            .max_content_size(1 << 10)
            .effort(effort);
        let builds = b.clone().concurrency(4).build(&samples).unwrap();
        check_builds(&builds, &levels, &test_of(&refs, u64::MAX));
        same(&builds, &b.clone().concurrency(1).build(&samples).unwrap());
        // More workers than the host runs.
        same(&builds, &b.concurrency(usize::MAX).build(&samples).unwrap());
    }
    // Samples above the memory are spread evenly.
    let memory = samples::bytes(&refs) / 3;
    let spread = samples::spread(&refs, memory);
    assert!(spread.len() < refs.len() && samples::bytes(&spread) <= memory);
    let builds = DictBuilder::new(&levels[..1])
        .max_content_size(1 << 10)
        .effort(1)
        .memory(memory)
        .build(&samples)
        .unwrap();
    let r = &builds[0];
    assert_eq!(r.train_samples + r.test_samples, spread.len());
    assert_eq!(r.train_bytes + r.test_bytes, samples::bytes(&spread));
    check_builds(&builds, &levels[..1], &test_of(&refs, memory));
}

/// Degenerate samples build dictionaries that the samples round-trip with, whose test sizes are
/// those of the test samples: samples shorter than 8 bytes, which have no 8-byte strings to
/// select, identical samples, empty samples among others, and zeros.
#[test]
fn degenerate_samples() {
    let rec = records(1, 300);
    let cases: [(&str, Vec<Vec<u8>>); 4] = [
        (
            "short",
            (0..40).map(|i| records(i, 1 + i as usize % 7)).collect(),
        ),
        ("identical", vec![rec.clone(); 40]),
        (
            "empty",
            (0..40)
                .map(|i| {
                    if i % 2 == 0 {
                        Vec::new()
                    } else {
                        records(i, 300)
                    }
                })
                .collect(),
        ),
        ("zeros", vec![vec![0; 300]; 40]),
    ];
    let levels = [Level::Fastest, Level::Smallest, Level::FastestSimd];
    for (name, samples) in &cases {
        let refs: Vec<&[u8]> = samples.iter().map(|s| &s[..]).collect();
        let test = test_of(&refs, u64::MAX);
        let builds = DictBuilder::new(&levels)
            .max_content_size(1 << 10)
            .build(samples)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        for b in &builds {
            let (info, short) = (b.dict.info(), *name == "short");
            reference::parse_dict(b.dict.as_bytes()).unwrap();
            // Without 8-byte strings, the content is empty, and the phrase book and tables too.
            let empty = info.content_size == 0 && info.phrase_entries.is_none();
            assert_eq!(
                empty && info.tables == [0; 5],
                short,
                "{name}, {:?}",
                b.level
            );
            assert!(info.content_size <= 1 << 10, "{name}, {:?}", b.level);
            assert!(
                b.size <= b.size_without,
                "{name}, {:?}: {} bytes, {} without",
                b.level,
                b.size,
                b.size_without
            );
            let size: usize = test.iter().map(|t| round_trip(&b.dict, t, b.level)).sum();
            assert_eq!(size as u64, b.size, "{name}, {:?}", b.level);
            for s in samples {
                round_trip(&b.dict, s, b.level);
            }
        }
    }
}

/// A stream in memory that counts the bytes read, and fails the reads that `fail` returns true for.
struct Reader<'a> {
    b: &'a [u8],
    read: Cell<u64>,
    fail: fn(u64) -> bool,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Reader {
            b,
            read: Cell::new(0),
            fail: |_| false,
        }
    }
}

impl ReadAt for Reader<'_> {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        self.b.read_exact_at(buf, offset)?;
        self.read.set(self.read.get() + buf.len() as u64);
        if (self.fail)(offset) {
            return Err(io::Error::other("read failed"));
        }
        Ok(())
    }
}

/// Go `TestDictBuildStream`: builds of a stream read the samples once, are the same at any
/// concurrency, and read fewer samples within less memory.
#[test]
fn build_stream() {
    // 32 blocks after 1 KiB of content, sampled whole.
    let (content, block, size) = (1 << 10, 4 << 10, 128 << 10);
    let data = records(7, size);
    let levels = [Level::Balanced, Level::BalancedSimd];
    let test_of = |memory: u64| {
        let pieces = samples::pieces(size as u64, block as u64, block as u64, memory);
        let pieces = samples::test_last(pieces);
        let test: Vec<&[u8]> = pieces[pieces.len() * 3 / 4..]
            .iter()
            .map(|p| &data[p.off as usize..(p.off + p.n) as usize])
            .collect();
        test
    };
    let mut super_fast: Option<Vec<DictBuild>> = None;
    for effort in [3, 1] {
        let b = DictBuilder::new(&levels)
            .max_content_size(content)
            .effort(effort);
        let r = Reader::new(&data);
        let builds = b
            .clone()
            .concurrency(4)
            .build_stream(&r, size as u64, block + content)
            .unwrap();
        let b0 = &builds[0];
        // Pass 2 reads every block but those of the test samples from effort 2, and the tables
        // step of the SIMD level every block but those too.
        let rest = size as u64 - b0.test_bytes;
        let pass2 = if effort > 1 { rest } else { 0 };
        assert_eq!(r.read.get(), size as u64 + pass2 + rest);
        assert_eq!(b0.train_samples + b0.test_samples, 32);
        assert_eq!(b0.train_bytes + b0.test_bytes, size as u64);
        check_builds(&builds, &levels, &test_of(super::MEMORY));
        let again = b
            .clone()
            .concurrency(1)
            .build_stream(&data, size as u64, block + content);
        same(&builds, &again.unwrap());

        let r = Reader::new(&data);
        let half = (size / 2) as u64;
        let builds = b
            .clone()
            .memory(half)
            .build_stream(&r, size as u64, block + content)
            .unwrap();
        let b0 = &builds[0];
        let rest = size as u64 - b0.test_bytes;
        let pass2 = if effort > 1 { rest } else { 0 };
        assert_eq!(r.read.get(), half + pass2 + rest);
        assert_eq!(b0.train_samples + b0.test_samples, 16);
        assert_eq!(b0.train_bytes + b0.test_bytes, half);
        check_builds(&builds, &levels, &test_of(half));

        // Level::SuperFast has no phrase book or copies to count, so pass 2 reads nothing, and
        // builds as effort 1.
        let r = Reader::new(&data);
        let b = DictBuilder::new(&[Level::SuperFast])
            .max_content_size(content)
            .effort(effort);
        let builds = b.build_stream(&r, size as u64, block + content).unwrap();
        assert_eq!(r.read.get(), size as u64);
        if let Some(sf) = &super_fast {
            same(sf, &builds);
        }
        super_fast = Some(builds);
    }

    // Streams shorter than their size fail the build, with UnexpectedEof.
    let b = DictBuilder::new(&levels[..1])
        .max_content_size(content)
        .effort(1);
    for short in [&data[..size / 2], &data[..size - 10]] {
        let e = b
            .build_stream(short, size as u64, block + content)
            .unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof);
    }
    // Reads that fill their buffer but fail fail the build.
    let r = Reader {
        fail: |_| true,
        ..Reader::new(&data)
    };
    let e = b
        .build_stream(&r, size as u64, block + content)
        .unwrap_err();
    assert_eq!(e.to_string(), "read failed");
}

/// Go `TestDictBuildWholeInput`: with whole_input, builds of a stream and of samples train on all
/// samples and test on the whole input, also samples beyond the memory, and are the same at any
/// concurrency. At effort 1, which keeps the content it chose, no candidate of cover compresses
/// the whole input to fewer bytes with the content it stores.
#[test]
#[cfg_attr(miri, ignore = "too slow for miri")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn whole_input() {
    let content = 4 << 10;
    let (size, block, levels) = (512 << 10, 32 << 10, [Level::Fastest, Level::BalancedSimd]);
    let data = records(7, size);
    let blocks: Vec<&[u8]> = data.chunks(block).collect();
    for effort in [3, 1] {
        let b = DictBuilder::new(&levels)
            .max_content_size(content)
            .effort(effort)
            .whole_input(true);
        let builds = b
            .clone()
            .concurrency(4)
            .build_stream(&data, size as u64, block + content)
            .unwrap();
        // Blocks of block bytes are sampled whole, and all build.
        let r = &builds[0];
        assert_eq!(
            (r.train_samples, r.train_bytes),
            (blocks.len(), size as u64)
        );
        check_builds(&builds, &levels, &blocks);
        let again = b
            .concurrency(1)
            .build_stream(&data, size as u64, block + content);
        same(&builds, &again.unwrap());
        if effort > 1 {
            continue;
        }
        let lens: Vec<usize> = blocks.iter().map(|b| b.len()).collect();
        let o = cover::OptimizeParams {
            per_sample: true,
            workers: 4,
            ..Default::default()
        };
        let cands = cover::candidates(&data, &lens, content, &o).unwrap();
        // The bytes of the whole input with c at the level of r, and of c as a dictionary stores
        // it. The first level only, as this compresses the input once for each candidate.
        let whole = |c: &[u8]| {
            let d = Dict::from_content(c, None).unwrap();
            let mut blk = Vec::new();
            let n: usize = blocks
                .iter()
                .map(|b| {
                    d.encode(&mut blk, b, r.level, None).unwrap();
                    blk.len()
                })
                .sum();
            n + store_smallest(c).len()
        };
        let chosen = whole(r.dict.content().bytes());
        for (i, (c, _)) in cands.iter().enumerate() {
            let n = whole(c);
            assert!(
                n >= chosen,
                "{:?}: candidate {i} gives {n} bytes, the chosen content {chosen}",
                r.level
            );
        }
    }

    // Samples test on all samples, also those that the memory leaves out of the build.
    let samples = record_samples(24, 8 << 10);
    let refs: Vec<&[u8]> = samples.iter().map(|s| &s[..]).collect();
    let b = DictBuilder::new(&levels)
        .max_content_size(content)
        .whole_input(true)
        .concurrency(4);
    let builds = b.build(&samples).unwrap();
    let r = &builds[0];
    assert_eq!(
        (r.train_samples, r.train_bytes),
        (refs.len(), samples::bytes(&refs))
    );
    check_builds(&builds, &levels, &refs);
    // The entries for the other levels follow every choice of the phrase books.
    let builds = b.phrases_any_level(true).build(&samples).unwrap();
    check_builds(&builds, &levels, &refs);
    let memory = samples::bytes(&refs) / 3;
    let builds = DictBuilder::new(&levels[..1])
        .max_content_size(content)
        .whole_input(true)
        .concurrency(4)
        .memory(memory)
        .build(&samples)
        .unwrap();
    let spread = samples::spread(&refs, memory);
    let r = &builds[0];
    assert_eq!(
        (r.train_samples, r.train_bytes, r.test_samples, r.test_bytes),
        (
            spread.len(),
            samples::bytes(&spread),
            refs.len(),
            samples::bytes(&refs)
        )
    );
}

/// Go `TestDictPieces`: [`samples::pieces`] takes the samples that a walk over every block takes,
/// which the dictionaries and their IDs depend on, and skips the blocks of a 1 TiB stream that a
/// small budget leaves.
#[test]
fn pieces() {
    let walk = |size: u64, step: u64, n: u64, budget: u64| {
        let total = size / step * n + n.min(size % step);
        let (mut out, mut seen, mut taken) = (Vec::new(), 0, 0);
        for off in (0..size).step_by(step as usize) {
            let l = n.min(size - off);
            seen += l;
            if samples::take(seen, taken + l, budget, total) {
                out.push(Piece { off, n: l });
                taken += l;
            }
        }
        out
    };
    let mut rng = Pcg::new(1, 1);
    let mut rand = |n: u64| rng.uint64() % n;
    for i in 0..20000 {
        let mut step = 1 + rand(1000);
        let mut n = if i % 3 == 0 { step } else { 1 + rand(step) };
        let mut blocks = 1 + rand(500);
        if i % 1000 == 0 {
            (step, n, blocks) = (1 << 20, 1 << 20, 1 + rand(1 << 20));
        }
        let size = 1 + rand(step * blocks);
        let total = size / step * n + n.min(size % step);
        let budget = 1 + if i % 4 == 0 {
            rand((total / 100).max(1))
        } else {
            rand(2 * total)
        };
        assert_eq!(
            samples::pieces(size, step, n, budget),
            walk(size, step, n, budget),
            "size {size}, step {step}, n {n}, budget {budget}"
        );
    }
    let p = samples::pieces(1 << 40, 256, 256, 1 << 20);
    assert_eq!(p.len(), 4096);
    assert_eq!(p[0].off, ((1 << 20) - 1) * 256);
    assert_eq!(p[p.len() - 1].off, (1 << 40) - 256);
    // The steps of the search must not wrap past the last block of the largest stream.
    let max = i64::MAX as u64;
    let p = samples::pieces(max, 1, 1, 3);
    let offs: Vec<u64> = p.iter().map(|p| p.off).collect();
    assert_eq!(offs, [max / 3, max / 3 * 2, max - 1]);
    let p = samples::pieces(u64::MAX, 1, 1, 3);
    assert_eq!(p.len(), 3);
}

/// Go `TestDictStreamSamples`: the samples of streams are the first bytes of blocks, spread evenly
/// within the memory, a quarter of them the test samples, picked with a fixed seed, and not the
/// last of 3 or more, read after one another into one buffer.
#[test]
fn stream_samples() {
    // Each 4-byte word holds its offset, so a sample shows where it starts.
    let file: Vec<u8> = (0..10300 / 4)
        .flat_map(|i| (i * 4u32).to_le_bytes())
        .collect();
    // The first 400 bytes of blocks of 1000, the last of 300, spread evenly within 2000 bytes.
    let pieces = samples::test_last(samples::pieces(file.len() as u64, 1000, 400, 2000));
    let offs: Vec<u64> = pieces.iter().map(|p| p.off).collect();
    assert_eq!(offs, [4000, 8000, 10000, 2000, 6000]);
    for p in &pieces {
        assert_eq!(p.n, 400.min(file.len() as u64 - p.off));
    }
    // Blocks shorter than BLOCK_START are samples as a whole: here the 6th and the last, which of
    // 2 is the test sample.
    let (buf, lens, _) =
        samples::stream_samples(&file, file.len() as u64, 1000, 2000, true).unwrap();
    assert_eq!(lens, [1000, 300]);
    assert_eq!(buf, [&file[5000..6000], &file[10000..]].concat());
    // Samples of a few bytes count PIECE_MIN bytes each against the budget, for what each takes
    // besides its bytes.
    let tiny = vec![0; 1 << 20];
    let (_, lens, _) = samples::stream_samples(&tiny, tiny.len() as u64, 1, 1 << 16, true).unwrap();
    assert_eq!(lens.len() as u64, (1 << 16) / PIECE_MIN);

    // A quarter of the samples, rounded up, are the test samples, not the last of 3 or more, each
    // part in its order. The same samples always pick the same: these are Go's.
    for n in 2..=40 {
        let got = samples::test_last((0..n).collect::<Vec<usize>>());
        let (train, test) = got.split_at(n * 3 / 4);
        assert!(train.is_sorted() && test.is_sorted(), "{n}: {got:?}");
        assert!(n == 2 || !test.contains(&(n - 1)), "{n}: {got:?}");
        let mut all = got.clone();
        all.sort_unstable();
        assert!(all.iter().copied().eq(0..n));
        let pinned: &[usize] = match n {
            2 => &[1],
            5 => &[0, 2],
            12 => &[0, 3, 8],
            _ => continue,
        };
        assert_eq!(test, pinned, "{n}");
    }
}

/// `ReadAt` reads what is at the offset, and fails with UnexpectedEof past the end. Files reject
/// offsets above `i64::MAX` as invalid.
#[test]
#[cfg(any(unix, windows))]
#[cfg_attr(miri, ignore = "Miri isolates the file system")]
fn read_at() {
    let data: Vec<u8> = (0..=255).collect();
    let path = std::env::temp_dir().join(format!("minlz-readat-{}", std::process::id()));
    std::fs::write(&path, &data).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let boxed = data.clone().into_boxed_slice();
    let arc = std::sync::Arc::new(std::fs::File::open(&path).unwrap());
    let readers: [&dyn ReadAt; 5] = [&&data[..], &data, &boxed, &file, &arc];
    for (i, r) in readers.into_iter().enumerate() {
        let mut buf = [0; 16];
        r.read_exact_at(&mut buf, 240).unwrap();
        assert_eq!(buf[..], data[240..]);
        r.read_exact_at(&mut buf[..0], 256).unwrap();
        let offs: &[u64] = if i < 3 {
            &[241, 1 << 40, u64::MAX]
        } else {
            &[241, 1 << 40]
        };
        for &off in offs {
            let e = r.read_exact_at(&mut buf, off).unwrap_err();
            assert_eq!(
                e.kind(),
                io::ErrorKind::UnexpectedEof,
                "reader {i} at {off}"
            );
        }
    }
    drop((file, arc));
    std::fs::remove_file(&path).unwrap();
}

/// `parallel` returns an error of its function, after which no more calls start.
#[test]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn parallel_error() {
    let calls = std::sync::atomic::AtomicUsize::new(0);
    for workers in [1, 4] {
        calls.store(0, std::sync::atomic::Ordering::Relaxed);
        let r = parallel(
            workers,
            1000,
            || (),
            |_, i| {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i == 10 {
                    Err(io::Error::other("stop"))
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(r.unwrap_err().to_string(), "stop");
        // Other workers may have taken every call before the error.
        assert!(workers > 1 || calls.load(std::sync::atomic::Ordering::Relaxed) == 11);
        let states = parallel(
            workers,
            1000,
            || 0,
            |s, _| {
                *s += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(states.iter().sum::<i32>(), 1000);
    }
}
