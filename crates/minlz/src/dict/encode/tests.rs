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

//! Ports of the type 2 and 3 parts of Go's `TestDictEncode*` (`dict_test.go`). Every block is
//! checked with the reference decoder; `tests/dict_fixtures.rs` compares the blocks with Go's.

use super::*;
use crate::MAX_DICT_CONTENT_SIZE;
use crate::block::max_encoded_len;
use crate::block::simd::decode_tests::TestDictTab;
use crate::block::simd::decode_tests::dict::{full_tables, test_simd_dict};
use crate::block::simd::{CODE_LENS, LITS};
use crate::dict::{SIMD_DICT_BLOCK_TYPE, SIMD_PHRASE_BLOCK_TYPE};
use crate::reference::{
    DictWalker, RefDict, SimdWalker, decode_block_dict, parse_dict, walk_block_dict,
};

pub(super) const LEVELS: [Level; 5] = [
    Level::SuperFast,
    Level::Fastest,
    Level::Balanced,
    Level::Smallest,
    Level::Ultra,
];

pub(super) const SIMD_LEVELS: [Level; 8] = [
    Level::SuperFastSimd,
    Level::FastestSimd,
    Level::BalancedSimd,
    Level::SmallestSimd,
    Level::UltraSimd,
    Level::SuperFastSimdDelta,
    Level::FastestSimdDelta,
    Level::BalancedSimdDelta,
];

/// The classic levels, then the SIMD levels.
const ALL_LEVELS: [Level; 13] = {
    let mut l = [Level::SuperFast; 13];
    let mut i = 0;
    while i < 13 {
        l[i] = if i < 5 { LEVELS[i] } else { SIMD_LEVELS[i - 5] };
        i += 1;
    }
    l
};

/// The levels of the tests that also run under Miri, which leaves out the large tables of the
/// Smallest and Ultra levels.
fn test_levels() -> &'static [Level] {
    const MIRI: [Level; 6] = [
        Level::SuperFast,
        Level::Fastest,
        Level::Balanced,
        Level::SuperFastSimd,
        Level::FastestSimd,
        Level::BalancedSimd,
    ];
    if cfg!(miri) { &MIRI } else { &ALL_LEVELS }
}

fn is_ultra(level: Level) -> bool {
    level == Level::Ultra || level == Level::UltraSimd
}

/// The tests encode large blocks only with optimizations.
pub(super) const SLOW: bool = cfg!(debug_assertions);

/// The words of [`records`]. Go's `testDictWords`.
const WORDS: [&str; 24] = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
    "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi",
    "psi", "omega",
];

/// A phrase book for [`records`]: the parts of the records between their values, and words with
/// what follows them. Go's `testDictRecordEntries`.
pub(super) fn record_entries() -> Vec<Vec<u8>> {
    let mut e: Vec<String> = [
        ",\"user\":\"",
        "\",\"tags\":[\"",
        "\"],\"score\":",
        ",\"key\":\"",
        "\"}\n{\"id\":",
    ]
    .map(String::from)
    .to_vec();
    for w in WORDS {
        e.extend([format!("{w}\",\""), format!("_{w}\",\"tags\":[\"")]);
    }
    for a in WORDS {
        e.extend(WORDS.map(|b| format!("\"{a}_{b}\",\"tags\":[\"")));
    }
    e.into_iter().map(String::into_bytes).collect()
}

/// A dictionary of content with the repeat position, if any, and the phrase book of entries.
pub(super) fn phrase_dict(content: &[u8], repeat: Option<usize>, entries: &[Vec<u8>]) -> Dict {
    Dict::with_phrases(
        content,
        repeat,
        &entries.iter().map(Vec::as_slice).collect::<Vec<_>>(),
    )
}

/// n bytes of text records made from seed. Records of any seed share their structure and words,
/// like the data that dictionaries are made for. Go's `testDictRecords`, with another generator.
pub(super) fn records(seed: u64, n: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut r = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let mut b = Vec::with_capacity(n + 256);
    while b.len() < n {
        let w: Vec<&str> = (0..4).map(|_| WORDS[r(24) as usize]).collect();
        b.extend_from_slice(
            format!(
                "{{\"id\":{},\"user\":\"{}_{}\",\"tags\":[\"{}\",\"{}\"],\"score\":{},\"key\":\"{:x}\"}}\n",
                r(1_000_000),
                w[0],
                w[1],
                w[2],
                w[3],
                r(1000),
                r(1 << 32)
            )
            .as_bytes(),
        );
    }
    b.truncate(n);
    b
}

pub(super) fn new_dict(content: &[u8], repeat: Option<usize>) -> Dict {
    Dict::from_content(content, repeat).unwrap()
}

pub(super) fn encode(d: &Dict, src: &[u8], level: Level) -> Vec<u8> {
    let mut b = Vec::new();
    d.encode(&mut b, src, level, None).unwrap();
    b
}

/// Checks that block, which d encoded from src at level, is of type 0, 1, or 3 at the classic
/// levels and 2 at the SIMD levels, or 5 and 4 with a phrase book, no larger than a stored block,
/// and decodes to src, also with the reference decoder. Go's `testDictCheck`.
fn check(d: &Dict, rd: &RefDict, src: &[u8], block: &[u8], level: Level, name: &str) {
    assert!(
        block.len() <= max_encoded_len(src.len()).unwrap(),
        "{name}: {} bytes encoded to {}",
        src.len(),
        block.len()
    );
    let typ = if level.is_simd() {
        [SIMD_DICT_BLOCK_TYPE, SIMD_PHRASE_BLOCK_TYPE]
    } else {
        [MINLZ_DICT_BLOCK_TYPE, MINLZ_PHRASE_BLOCK_TYPE]
    };
    match d.block_header(block) {
        Ok(None) => {}
        Ok(Some(b)) if b.typ == typ[0] || b.typ == typ[1] && d.phrases().is_some() => {}
        Ok(Some(b)) => panic!("{name}: block type {}", b.typ),
        Err(e) => panic!("{name}: {e}"),
    }
    assert_eq!(
        crate::decoded_len(block),
        Ok(src.len()),
        "{name}: decoded_len"
    );
    let mut out = Vec::new();
    match d.decode(&mut out, block) {
        Ok(()) => assert!(out == src, "{name}: the block decodes to other bytes"),
        Err(e) => panic!("{name}: {e}"),
    }
    match decode_block_dict(block, Some(rd)) {
        Ok(out) => assert!(out == src, "{name}: the block decodes to other bytes"),
        Err(e) => panic!("{name}: reference: {e}"),
    }
}

pub(super) fn ref_dict(d: &Dict) -> RefDict {
    parse_dict(d.as_bytes()).unwrap()
}

/// The setups of a level that the tests force: every one, and the default.
const SETUPS: [Option<Setup>; 5] = [
    None,
    Some(Setup::C),
    Some(Setup::A),
    Some(Setup::F),
    Some(Setup::B),
];

/// TestDictEncode: blocks encoded with dictionaries decode, and the setups encode them alike, as
/// each starts the block from the same tables. Setup B has tables of its own, so its blocks
/// compare among themselves. Dictionary tables change only SIMD blocks.
#[test]
#[cfg_attr(miri, ignore = "large blocks")]
fn encode_setups() {
    let content = records(1, MAX_DICT_CONTENT_SIZE);
    let tabs = full_tables();
    let with_tables = |c: &[u8], r| test_simd_dict(c, r, Some(&tabs), None).0;
    let dicts = [
        ("empty", new_dict(&[], None)),
        ("empty-tables", with_tables(&[], None)),
        ("small", new_dict(&content[..300], Some(280))),
        ("small-tables", with_tables(&content[..300], None)),
        ("128K", new_dict(&content, None)),
        (
            "128K-repeat",
            new_dict(&content, Some(MAX_DICT_CONTENT_SIZE - 100)),
        ),
        ("128K-repeat-tables", with_tables(&content, Some(1000))),
    ];
    let recs = records(2, MAX_BLOCK_SIZE);
    for (name, d) in &dicts {
        let (rd, cl) = (ref_dict(d), d.content_size());
        let mut sizes = vec![1, 15, 16, 17, 100, 1 << 10, 4 << 10, 16 << 10, 64 << 10];
        if cl < 64 << 10 {
            // The largest block of the classes with 16 bit entries.
            sizes.push((64 << 10) - cl);
        }
        // One dictionary takes the large blocks, which reach the largest size classes.
        if *name == "128K-repeat" && !SLOW {
            sizes.extend([1 << 20, MAX_BLOCK_SIZE - cl]);
        }
        for n in sizes {
            // Blocks start at the repeat position, or with the last byte of the content.
            let start = cl - cl.min(d.repeat());
            let src: Vec<u8> = [&content[start..cl], &recs[..n]].concat()[..n].to_vec();
            for level in ALL_LEVELS {
                let ultra = is_ultra(level);
                if ultra && (n > 1 << 20 || SLOW && n > 64 << 10) {
                    continue;
                }
                let setups = if ultra { &SETUPS[1..4] } else { &SETUPS[..] };
                let mut first: [Option<Vec<u8>>; 2] = [None, None];
                let mut def = None;
                for &setup in setups {
                    let _g = force_setup(setup);
                    let g = usize::from(setup_for(level, n) == Setup::B);
                    let name = format!("{name}, {n} bytes, {level:?}, setup {setup:?}");
                    let b = encode(d, &src, level);
                    check(d, &rd, &src, &b, level, &name);
                    def.get_or_insert_with(|| b.clone());
                    match &first[g] {
                        None => first[g] = Some(b),
                        Some(f) => assert!(*f == b, "{name}: differs from the first setup"),
                    }
                }
                if cl == MAX_DICT_CONTENT_SIZE && n == 1 << 10 {
                    let mut plain = Vec::new();
                    crate::encode(&mut plain, &src, level).unwrap();
                    let def = def.unwrap();
                    assert!(
                        def.len() < plain.len(),
                        "{name}, {level:?}: {} bytes with the dictionary, {} without",
                        def.len(),
                        plain.len()
                    );
                }
            }
        }
    }
}

/// TestDictEncodeTooLarge: blocks that don't fit after the content give TooLarge.
#[test]
fn encode_too_large() {
    let d = new_dict(&records(1, 64 << 10), None);
    let src = vec![0; MAX_BLOCK_SIZE - d.content_size() + 1];
    for level in ALL_LEVELS {
        assert!(
            matches!(
                d.encode(&mut Vec::new(), &src, level, None),
                Err(Error::TooLarge)
            ),
            "{level:?}"
        );
    }
    let c = d.content_size();
    assert!(!block_fits(c, usize::MAX - c / 2));
    assert!(!block_fits(c, MAX_BLOCK_SIZE - c + 1));
    assert!(block_fits(c, MAX_BLOCK_SIZE - c));
}

/// The largest block after content of 128 KiB encodes at every level, with the largest tables and
/// buffers; at the Ultra levels only with optimizations.
#[test]
#[cfg_attr(miri, ignore = "8 MiB blocks")]
fn encode_max_size() {
    let content = records(1, MAX_DICT_CONTENT_SIZE);
    let d = new_dict(&content, Some(1000));
    let rd = ref_dict(&d);
    let src = records(2, MAX_BLOCK_SIZE - d.content_size());
    for level in ALL_LEVELS {
        if SLOW && is_ultra(level) {
            continue;
        }
        let b = encode(&d, &src, level);
        check(&d, &rd, &src, &b, level, &format!("{level:?}"));
        assert!(b.len() < src.len() / 2, "{level:?}: {} bytes", b.len());
    }
}

/// TestDictEncodeRepeat: blocks that start at the repeat position start with a repeat, at the
/// levels that look for repeats first and extend them back.
#[test]
#[cfg_attr(miri, ignore = "100 KiB content and the tables of Smallest")]
fn encode_repeat() {
    let content = records(1, 100 << 10);
    let d = new_dict(&content, Some(50 << 10));
    let rd = ref_dict(&d);
    // After the bytes at the repeat position, nothing matches.
    let mut src = content[50 << 10..][..400].to_vec();
    let mut x = 1u64;
    src.extend((0..600).map(|_| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 56) as u8
    }));
    for level in [Level::Fastest, Level::Smallest, Level::Ultra] {
        let b = encode(&d, &src, level);
        check(&d, &rd, &src, &b, level, &format!("{level:?}"));
        assert!(b.len() >= 6 && b[5] & 7 == 4, "{level:?}: no repeat first");
    }
}

/// Blocks of up to Go's `dictSmallBlock` bytes, whose stored form Go writes to a buffer of the
/// pool, go after what dst holds, and are stored when not smaller: at the SIMD levels all of up
/// to MIN_SAVING bytes.
#[test]
#[cfg_attr(miri, ignore = "the tables of Smallest and Ultra")]
fn small_blocks() {
    let content = records(1, 4 << 10);
    let d = new_dict(&content, Some(100));
    let rd = ref_dict(&d);
    let mut x = 7u64;
    for n in (14..=300).step_by(7) {
        let mut src = records(3, n);
        if n % 2 == 1 {
            // Bytes that don't compress.
            src.iter_mut().for_each(|b| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (x >> 56) as u8;
            });
        }
        for level in ALL_LEVELS {
            let mut dst = b"prefix".to_vec();
            d.append_encoded(&mut dst, &src, level, None).unwrap();
            assert_eq!(&dst[..6], b"prefix");
            let name = format!("{n} bytes, {level:?}");
            check(&d, &rd, &src, &dst[6..], level, &name);
            if d.block_header(&dst[6..]).unwrap().is_none() || level.is_simd() && n <= MIN_SAVING {
                assert_eq!(dst[6..8], [0, 0], "{name}: not stored");
            }
        }
    }
}

/// The most idle entries of the pools of d.
fn held(d: &Dict) -> usize {
    let enc = d.encoder();
    let mut n = lock(&enc.bufs).len();
    for t in &enc.tabs {
        n = n.max(lock(&t.work).len()).max(lock(&t.clean).len());
    }
    for s in enc.ultra.iter().filter_map(OnceLock::get) {
        n = n.max(s.idle());
    }
    n
}

/// TestDictEncodeConcurrent: threads that share a dictionary encode as one does.
#[test]
#[cfg_attr(miri, ignore = "threads")]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn encode_concurrent() {
    let d = new_dict(&records(1, 32 << 10), Some(1000));
    let recs = records(2, 64 << 10);
    let srcs = [&recs[..100], &recs[100..5000], &recs[5000..]];
    let want: Vec<Vec<u8>> = ALL_LEVELS
        .iter()
        .flat_map(|&l| srcs.iter().map(move |s| (l, s)))
        .map(|(l, s)| encode(&d, s, l))
        .collect();
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| {
                for (i, w) in want.iter().enumerate() {
                    let (l, s) = (ALL_LEVELS[i / srcs.len()], srcs[i % srcs.len()]);
                    assert!(encode(&d, s, l) == *w, "{l:?}, block {}", i % srcs.len());
                }
            });
        }
    });
    // The pools keep what the threads used at once, up to the limit, which set_max_idle_tables
    // lowers at once, also for the clones of the dictionary.
    assert!(held(&d) <= d.inner.keep.load(Relaxed));
    let c = d.clone();
    for keep in [1, 0] {
        c.set_max_idle_tables(keep);
        assert!(held(&d) <= keep, "limit {keep}");
        for (i, w) in want.iter().enumerate() {
            let (l, s) = (ALL_LEVELS[i / srcs.len()], srcs[i % srcs.len()]);
            assert!(
                encode(&d, s, l) == *w,
                "limit {keep}: {l:?}, block {}",
                i % srcs.len()
            );
        }
        assert!(held(&d) <= keep, "limit {keep}, after encoding");
    }
}

/// Threads encode as one does while another changes the limit of idle tables, which the pools
/// keep to once it stays put.
#[test]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn encode_while_limit_changes() {
    let (levels, miri) = (test_levels(), cfg!(miri));
    let (threads, rounds) = if miri { (2, 1) } else { (8, 10) };
    let d = new_dict(
        &records(1, if miri { 4 << 10 } else { 32 << 10 }),
        Some(1000),
    );
    let recs = records(2, if miri { 1 << 10 } else { 8 << 10 });
    let srcs = [&recs[..100], &recs[100..]];
    let want: Vec<Vec<u8>> = levels
        .iter()
        .flat_map(|&l| srcs.iter().map(move |s| (l, s)))
        .map(|(l, s)| encode(&d, s, l))
        .collect();
    std::thread::scope(|sc| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(|| {
                    for _ in 0..rounds {
                        for (i, w) in want.iter().enumerate() {
                            let (l, s) = (levels[i / srcs.len()], srcs[i % srcs.len()]);
                            assert!(encode(&d, s, l) == *w, "{l:?}, block {}", i % srcs.len());
                        }
                    }
                })
            })
            .collect();
        // Until the workers end, also by a panic, which the scope then reports.
        let c = d.clone();
        for keep in [0, 4].into_iter().cycle() {
            if workers.iter().all(|w| w.is_finished()) {
                break;
            }
            c.set_max_idle_tables(keep);
            std::thread::yield_now();
        }
    });
    d.set_max_idle_tables(1);
    assert!(held(&d) <= 1);
    for (i, w) in want.iter().enumerate() {
        let (l, s) = (levels[i / srcs.len()], srcs[i % srcs.len()]);
        assert!(encode(&d, s, l) == *w, "after: {l:?}");
    }
    assert!(held(&d) <= 1, "after encoding");
}

/// A limit set before the first encode builds no encoder state, and the pools keep to it.
#[test]
fn limit_before_encoding() {
    let d = new_dict(&records(1, 4 << 10), Some(100));
    d.set_max_idle_tables(0);
    assert!(d.inner.enc.get().is_none());
    let src = records(2, 1000);
    for &level in test_levels() {
        encode(&d, &src, level);
    }
    assert_eq!(held(&d), 0);
}

/// Contents shorter than the hashes of the encoders, which read 8 bytes at a position, and than
/// the last positions that setups insert, with and without a phrase book, at every level and
/// setup; blocks of over 64 KiB only with optimizations, and fewer under Miri.
#[test]
fn small_contents() {
    let (contents, sizes): (Vec<usize>, &[usize]) = if cfg!(miri) {
        (vec![1, 7], &[17, 65])
    } else {
        ((0..=9).collect(), &[16, 17, 65, 1000, 70000])
    };
    let recs = records(1, sizes[sizes.len() - 1] + 9);
    let ents = record_entries();
    for cl in contents {
        let content = &recs[..cl];
        for d in [new_dict(content, None), phrase_dict(content, None, &ents)] {
            let rd = ref_dict(&d);
            // Blocks of over 64 KiB take tables of 32 bit entries.
            for &n in sizes {
                if SLOW && n > 64 << 10 {
                    continue;
                }
                let src = &recs[cl..cl + n];
                for &level in test_levels() {
                    let setups = if is_ultra(level) {
                        &SETUPS[..4]
                    } else {
                        &SETUPS[..]
                    };
                    for &setup in setups {
                        let _g = force_setup(setup);
                        let name = format!(
                            "content {cl}, phrases {}, {n} bytes, {level:?}, setup {setup:?}",
                            d.phrases().is_some()
                        );
                        check(&d, &rd, src, &encode(&d, src, level), level, &name);
                    }
                }
            }
        }
    }
}

/// The defaults of setup_for, Go's `dictSetupFor`.
#[test]
fn setups_by_size() {
    let cases = [
        (Level::SuperFast, 16 << 10, Setup::B),
        (Level::SuperFast, (16 << 10) + 1, Setup::A),
        (Level::Fastest, 32 << 10, Setup::B),
        (Level::Fastest, (32 << 10) + 1, Setup::A),
        (Level::Balanced, 16 << 10, Setup::B),
        (Level::Balanced, (16 << 10) + 1, Setup::A),
        (Level::Smallest, 16, Setup::F),
        (Level::Smallest, 512 << 10, Setup::F),
        (Level::Smallest, (512 << 10) + 1, Setup::C),
        (Level::Ultra, 16, Setup::F),
        (Level::Ultra, 8 << 20, Setup::F),
    ];
    for (level, n, want) in cases {
        assert_eq!(setup_for(level, n), want, "{level:?}, {n} bytes");
    }
    let _g = force_setup(Some(Setup::B));
    assert_eq!(setup_for(Level::SuperFast, 64 << 10), Setup::B);
    assert_eq!(setup_for(Level::SuperFast, (64 << 10) + 1), Setup::A);
    assert_eq!(setup_for(Level::Smallest, 100), Setup::F);
    let _g = force_setup(Some(Setup::C));
    assert_eq!(setup_for(Level::Fastest, 100), Setup::C);
    assert_eq!(setup_for(Level::Ultra, 100), Setup::C);
}

/// Checks that the positions in the tables w of class c hash to their slots in buf. Slots that
/// hold 0 may be empty.
fn check_class(c: usize, w: &Work, buf: &[u8], name: &str) {
    let cl = &CLASSES[c];
    for (i, &(bits, hash)) in cl.tabs.iter().enumerate() {
        if bits == 0 {
            break;
        }
        let h = Hasher::new(hash, bits);
        let p: Vec<usize> = match cl.kind {
            Kind::U16 => w.u16[i].iter().map(|&p| p as usize).collect(),
            Kind::U32 => w.u32[i].iter().map(|&p| p as usize).collect(),
            Kind::U64 => w.u64[i].iter().map(|&p| p as u32 as usize).collect(),
        };
        for (x, &p) in p.iter().enumerate() {
            assert!(
                p == 0 || p < buf.len() && h.at_tail(buf, p) == x,
                "{name}: class {c}, table {i}: slot {x} holds position {p}"
            );
        }
    }
}

/// TestDictClassTables: after a block with setup C, every position in the tables of a size class
/// hashes to its slot as CLASSES says. Masters and the restore of setup F hash the same way.
#[test]
#[cfg_attr(miri, ignore = "large blocks")]
fn class_tables() {
    let _g = force_setup(Some(Setup::C));
    let recs = records(2, 3 << 20);
    let mut sizes = vec![100, 1000, 5000, 20000, 70000, 600000];
    if !SLOW {
        sizes.push(2_500_000);
    }
    let mut seen = [false; CLASS_COUNT];
    for (cl, book) in [100, 2 << 10, 100 << 10]
        .into_iter()
        .flat_map(|c| [(c, false), (c, true)])
    {
        let content = records(1, cl);
        // With a phrase book, Fastest and Balanced take the classes of type 5.
        let d = match book {
            false => new_dict(&content, None),
            true => Dict::with_phrases(&content, None, &[]),
        };
        for &n in &sizes {
            let src = &recs[..n];
            let buf = [&content[..], src].concat();
            for level in [
                Level::SuperFast,
                Level::Fastest,
                Level::Balanced,
                Level::SuperFastSimd,
                Level::FastestSimd,
                Level::BalancedSimd,
            ] {
                encode(&d, src, level);
                for (c, t) in d.encoder().tabs.iter().enumerate() {
                    for w in lock(&t.work).iter() {
                        seen[c] = true;
                        check_class(c, w, &buf, &format!("content {cl}, {n} bytes, {level:?}"));
                    }
                }
            }
        }
    }
    // The tables of Smallest with setup C aren't the dictionary's. Type 5 at Fastest and
    // Balanced takes its largest classes for blocks over 2 MiB.
    let mut want = [true; CLASS_COUNT];
    want[BEST] = false;
    if SLOW {
        (want[BLOCK5_GO], want[BETTER5_GO]) = (false, false);
    }
    assert_eq!(seen, want);
}

/// Checks that the tables of setup F in the pools of d are as the masters, and the heads of the
/// trees of Ultra as the snapshots, and returns how many it checked. Go's `testDictMasters`.
pub(super) fn check_masters(d: &Dict, name: &str) -> usize {
    let mut checked = 0;
    for (c, t) in d.encoder().tabs.iter().enumerate() {
        for w in lock(&t.clean).iter() {
            let m = d.dict_master(c);
            assert!(
                w.u16 == m.u16 && w.u32 == m.u32 && w.u64 == m.u64,
                "{name}: class {c}: tables differ from the masters"
            );
            checked += 1;
        }
    }
    for (bits, s) in d.encoder().ultra.iter().enumerate() {
        if let Some(s) = s.get() {
            assert!(
                s.heads_as_snapshot(),
                "{name}: heads of {bits} bits differ from the snapshot"
            );
            checked += 1;
        }
    }
    checked
}

/// TestDictEncodeHistory: a block encodes the same after other blocks as first, with every setup.
/// With setup F, a slot that the restore misses keeps a position of an earlier block, which can
/// point past the end of the next one.
#[test]
#[cfg_attr(miri, ignore = "large blocks")]
fn encode_history() {
    let recs = records(2, 6 << 20);
    let mut sizes = vec![100, 5000, 70 << 10];
    if !SLOW {
        sizes.push(600 << 10);
    }
    let mut checked = 0;
    let book = record_entries();
    for setup in [Setup::C, Setup::A, Setup::F, Setup::B] {
        let _g = force_setup(Some(setup));
        for level in ALL_LEVELS {
            // Small content keeps small blocks in the small size classes. A phrase book makes
            // blocks of type 5.
            for (content, ents) in [
                (records(1, 2 << 10), None),
                (records(1, 100 << 10), None),
                (records(1, 2 << 10), Some(&book)),
            ] {
                let new = || match ents {
                    None => new_dict(&content, Some(1000)),
                    Some(e) => phrase_dict(&content, Some(1000), e),
                };
                for &n in &sizes {
                    if is_ultra(level) && n > 64 << 10 {
                        continue;
                    }
                    let b = &recs[..n];
                    let want = encode(&new(), b, level);
                    let d = new();
                    // Blocks of other sizes write other slots.
                    for (i, m) in [n, 3 * n, n / 3, n].into_iter().enumerate() {
                        encode(&d, &recs[(i + 1) << 20..][..m], level);
                    }
                    let name = format!(
                        "setup {setup:?}, {level:?}, content {}, book {}, {n} bytes",
                        content.len(),
                        ents.is_some()
                    );
                    assert!(
                        encode(&d, b, level) == want,
                        "{name}: the block differs after others"
                    );
                    if setup == Setup::F {
                        checked += check_masters(&d, &name);
                    }
                }
            }
        }
    }
    assert!(checked > 0, "no tables of setup F came back");
}

/// TestDictRestoreMasters: setup F leaves the tables as the masters after every block, at every
/// level, which covers every size class: blocks of up to replay_max bytes restore the slots of
/// their positions, and larger ones copy the masters. A slot that the restore misses keeps a
/// position of the block, which only shows as worse compression, or as a match past the end of a
/// later block. The blocks have sizes just below, at and above the replay_max of each class, and
/// small ones, after content of sizes that take each class.
#[test]
#[cfg_attr(miri, ignore = "large blocks")]
fn restore_masters() {
    let _g = force_setup(Some(Setup::F));
    let mut sizes = vec![1, 9, 100];
    for c in &CLASSES {
        if c.replay_max <= 64 << 10 || !SLOW {
            sizes.extend([c.replay_max - 1, c.replay_max, c.replay_max + 1]);
        }
    }
    sizes.sort();
    sizes.dedup();
    let recs = records(2, 2 << 20);
    let mut checked = 0;
    let book = record_entries();
    for (cl, t5) in [300, 2 << 10, 8 << 10, 32 << 10, 100 << 10]
        .into_iter()
        .flat_map(|c| [(c, false), (c, true)])
    {
        // With a phrase book, Fastest and Balanced take the classes of type 5.
        let d = match t5 {
            false => new_dict(&records(1, cl), Some(cl / 2)),
            true => phrase_dict(&records(1, cl), Some(cl / 2), &book),
        };
        for level in ALL_LEVELS {
            for (i, &n) in sizes.iter().enumerate() {
                // Ultra is slow on large blocks, for which it copies the heads instead of
                // restoring them.
                if is_ultra(level) && n > 64 << 10 {
                    continue;
                }
                encode(&d, &recs[i << 10..][..n], level);
                let name = format!("{level:?}, content {cl}, book {t5}, {n} bytes");
                checked += check_masters(&d, &name);
            }
        }
    }
    assert!(checked > 0, "no tables of setup F came back");
}

/// Setup F with Ultra lends the heads to small blocks only, and they come back as the snapshot.
#[test]
#[cfg_attr(miri, ignore = "100 KiB content")]
fn ultra_lends_heads() {
    let content = records(1, 100 << 10);
    let d = new_dict(&content, Some(1000));
    let rd = ref_dict(&d);
    let recs = records(2, 64 << 10);
    for n in [16, 1000, 2048, 2049, 4096, 64 << 10] {
        for level in [Level::Ultra, Level::UltraSimd] {
            let buf = [&content[..], &recs[..n]].concat();
            let (s, lend) = d.ultra_snap(level, &buf);
            let bits = block::ultra_hash_bits(buf.len());
            assert!(s.is_some());
            assert_eq!(lend, n <= 1 << bits >> 6, "{n} bytes");
            let b = encode(&d, &recs[..n], level);
            let name = format!("{n} bytes, {level:?}");
            check(&d, &rd, &recs[..n], &b, level, &name);
            check_masters(&d, &name);
        }
    }
}

/// The seeds of Go's `FuzzDictEncodeContent`, and random contents, blocks, repeat positions and
/// setups: every classic level encodes a block that decodes.
#[test]
#[cfg_attr(miri, ignore = "the tables of Smallest and Ultra")]
fn encode_content_cases() {
    let content = records(1, 4 << 10);
    // Content, block, repeat position and setup.
    type Case = (Vec<u8>, Vec<u8>, Option<usize>, Option<Setup>);
    let mut cases: Vec<Case> = vec![
        (content.clone(), records(2, 2 << 10), Some(99), None),
        (
            content.clone(),
            content[1000..3000].to_vec(),
            None,
            Some(Setup::A),
        ),
        (
            content[..20].to_vec(),
            b"ab".repeat(100),
            Some(18),
            Some(Setup::F),
        ),
        (
            Vec::new(),
            b"no content, so type 0".to_vec(),
            None,
            Some(Setup::C),
        ),
        // From the repeat position on.
        (
            content.clone(),
            content[3000..].to_vec(),
            Some(3000),
            Some(Setup::C),
        ),
        // Setup B, also above its default size.
        (
            content.clone(),
            records(4, 20 << 10),
            Some(999),
            Some(Setup::B),
        ),
    ];
    let mut x = 0x853c_49e6_748f_ea9b_u64;
    let mut r = move |n: usize| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((x >> 33) as usize) % n.max(1)
    };
    for i in 0..200 {
        let recs = records(i + 10, 24 << 10);
        let (cl, n) = (r(4 << 10), r(20 << 10));
        let mut c = recs[..cl].to_vec();
        let mut src = recs[cl..cl + n].to_vec();
        // Some bytes of noise, or blocks of the content.
        match r(4) {
            0 => c.iter_mut().for_each(|b| *b = r(256) as u8),
            1 => src
                .iter_mut()
                .step_by(r(16) + 1)
                .for_each(|b| *b = r(256) as u8),
            2 if cl > 0 => src = c[r(cl)..].iter().cycle().take(n).copied().collect(),
            _ => {}
        }
        let repeat = (cl > 0 && r(2) == 0).then(|| r(cl));
        let setup = [
            None,
            Some(Setup::C),
            Some(Setup::A),
            Some(Setup::F),
            Some(Setup::B),
        ][r(5)];
        cases.push((c, src, repeat, setup));
    }
    for (c, src, repeat, setup) in cases {
        let d = new_dict(&c, repeat);
        let rd = ref_dict(&d);
        let _g = force_setup(setup);
        for level in ALL_LEVELS {
            let name = format!(
                "content {}, {} bytes, repeat {repeat:?}, setup {setup:?}, {level:?}",
                c.len(),
                src.len()
            );
            check(&d, &rd, &src, &encode(&d, &src, level), level, &name);
        }
    }
}

/// The excerpt of Tom Sawyer in the repository's testdata.
fn sawyer() -> Vec<u8> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/Mark.Twain-Tom.Sawyer.txt");
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// n random bytes, which don't compress.
pub(super) fn noise(seed: u64, n: usize) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 56) as u8
        })
        .collect()
}

/// TestDictEncodeSIMD: the SIMD levels encode blocks of type 2 after content of 0 to 128 KiB,
/// with and without a repeat position, or store them. Blocks copy from the content where it
/// holds the input.
#[test]
#[cfg_attr(miri, ignore = "large blocks")]
fn simd_blocks() {
    let text = sawyer();
    // The text in pieces, so matches end.
    let mut x = 5u64;
    let mut r = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    };
    let mut big = Vec::new();
    while big.len() < 300 << 10 {
        let p = r(text.len() - 100);
        big.extend_from_slice(&text[p..p + 100 + r(text.len() - p - 100)]);
        big.push(r(256) as u8);
    }
    let random = noise(5, 5000);
    let mut inputs = vec![
        &text[7000..7090],
        &text[7000..9000],
        &text[9000..],
        &random[..],
        &big[..20 << 10],
    ];
    if !SLOW {
        inputs.push(&big[..300 << 10]);
    }
    let contents = [
        &[][..],
        &text[..100],
        &text[..9000],
        &big[100 << 10..][..MAX_DICT_CONTENT_SIZE],
    ];
    for content in contents {
        for rep in [None, Some(content.len() / 2)] {
            if rep.is_some_and(|r| r >= content.len()) {
                continue;
            }
            let d = new_dict(content, rep);
            let rd = ref_dict(&d);
            for level in SIMD_LEVELS {
                for &src in &inputs {
                    let name = format!(
                        "content {}, repeat {rep:?}, {level:?}, {} bytes",
                        content.len(),
                        src.len()
                    );
                    let b = encode(&d, src, level);
                    check(&d, &rd, src, &b, level, &name);
                    // Only random data, and short inputs that the content doesn't hold, are
                    // stored.
                    let stored = src == &random[..] || src.len() < 100 && content.len() < 9000;
                    match d.block_header(&b).unwrap() {
                        None => assert!(stored && b[1] == 0, "{name}: not of type 2"),
                        Some(h) => assert!(
                            !stored && h.typ == SIMD_DICT_BLOCK_TYPE && h.size == src.len(),
                            "{name}: type {}, size {}",
                            h.typ,
                            h.size
                        ),
                    }
                    if content.len() > 9000 && src.len() <= 2000 {
                        let mut plain = Vec::new();
                        crate::encode(&mut plain, src, level).unwrap();
                        assert!(
                            b.len() < plain.len() / 2,
                            "{name}: {} bytes, {} without the content",
                            b.len(),
                            plain.len()
                        );
                    }
                }
            }
        }
    }
    let d = new_dict(&text, None);
    let src = vec![0; MAX_BLOCK_SIZE - text.len() + 1];
    assert!(matches!(
        d.encode(&mut Vec::new(), &src, Level::FastestSimd, None),
        Err(Error::TooLarge)
    ));
}

/// Adds the modes of the records of the SIMD block b of rd to modes, by the streams of
/// [`SimdWalker`]: 5 is the literals.
pub(super) fn simd_modes(rd: &RefDict, b: &[u8], modes: &mut [[usize; 8]; 6]) {
    struct W<'a>(&'a mut [[usize; 8]; 6]);
    impl SimdWalker for W<'_> {
        fn entry(&mut self, stream: usize, mode: usize, _: usize, _: usize, _: usize) {
            self.0[stream][mode] += 1;
        }
    }
    impl DictWalker for W<'_> {
        fn simd(&mut self) -> Option<&mut dyn SimdWalker> {
            Some(self)
        }
    }
    walk_block_dict(b, Some(rd), &mut W(modes)).unwrap();
}

/// TestDictEncodeSIMDTables: blocks of text select dictionary tables, which cost them no table
/// bytes, among them a literal table made for the text, and are hardly larger than with tables of
/// their own.
#[test]
#[cfg_attr(miri, ignore = "the tables of Smallest and Ultra")]
fn simd_tables() {
    let text = sawyer();
    let mut tabs = full_tables();
    let mut h = [1u64; 256];
    for &c in &text {
        h[c as usize] += 1;
    }
    let mut lens = [0; 256];
    assert!(crate::pivco::build_lengths(&h, &mut lens));
    tabs[LITS][2] = TestDictTab {
        mode: CODE_LENS,
        l: lens.to_vec(),
    };
    let with = test_simd_dict(&text[..1000], Some(10), Some(&tabs), None).0;
    let without = test_simd_dict(&text[..1000], Some(10), None, None).0;
    let rd = ref_dict(&with);
    for level in SIMD_LEVELS {
        let mut modes = [[0; 8]; 6];
        let (mut size, mut plain) = (0, 0);
        for i in (2000..=text.len() - 1500).step_by(1500) {
            let src = &text[i..i + 1500];
            let b = encode(&with, src, level);
            check(&with, &rd, src, &b, level, &format!("{level:?} at {i}"));
            simd_modes(&rd, &b, &mut modes);
            size += b.len();
            plain += encode(&without, src, level).len();
        }
        // The literal table of the dictionary, mode 7, codes the plain literals. Delta literals
        // of text don't fit it.
        let delta = matches!(
            level,
            Level::SuperFastSimdDelta | Level::FastestSimdDelta | Level::BalancedSimdDelta
        );
        assert!(
            modes[5][7] > 0 || delta,
            "{level:?}: literal modes {:?}",
            modes[5]
        );
        // A dictionary table may be a little larger than a table of the block's own.
        assert!(
            size <= plain + plain / 100,
            "{level:?}: {size} bytes, {plain} without tables"
        );
    }
}

/// TestDictEncodeSmallFirst: blocks of up to MIN_SAVING bytes, which no SIMD block saves enough
/// of, are stored without building the encoder state of a fresh dictionary.
#[test]
fn simd_small_first() {
    let content = records(1, 64 << 10);
    let src = records(2, MIN_SAVING);
    for level in SIMD_LEVELS {
        for n in [MIN_NON_LITERAL_BLOCK_SIZE, 32, MIN_SAVING] {
            let d = new_dict(&content, Some(0));
            let mut b = Vec::new();
            block::encode_uncompressed(&mut b, &src[..n]);
            assert!(encode(&d, &src[..n], level) == b, "{level:?}, {n} bytes");
            assert!(
                d.inner.enc.get().is_none(),
                "{level:?}, {n} bytes: state built"
            );
        }
    }
}

/// Stream chunks at the SIMD levels: blocks of type 2 after the content in front of them, as
/// Dict::encode writes them, or 0 when no smaller than the block.
#[test]
#[cfg_attr(miri, ignore = "the tables of Smallest and Ultra")]
fn simd_chunks() {
    let content = records(1, 32 << 10);
    let d = new_dict(&content, Some(1000));
    for level in SIMD_LEVELS {
        for src in [
            records(2, 64),
            records(2, 65),
            records(2, 20 << 10),
            noise(3, 4000),
        ] {
            let buf = [&content[..], &src].concat();
            let mut dst = vec![7; 3];
            let n = encode_simd_chunk(&d, &mut dst, 3, &buf, level, &EncodeOptions::new()).unwrap();
            let b = encode(&d, &src, level);
            let name = format!("{level:?}, {} bytes", src.len());
            assert_eq!(dst[..3], [7; 3], "{name}");
            match d.block_header(&b).unwrap() {
                Some(_) => assert!(n > 0 && dst[3..3 + n] == b[1..], "{name}: differs"),
                None => assert_eq!(n, 0, "{name}: not stored"),
            }
        }
    }
}
