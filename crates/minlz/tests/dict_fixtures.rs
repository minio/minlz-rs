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

//! Dictionaries, blocks and streams of the Go implementation, `tests/fixtures/dict.zip`, written by
//! `_helpers/dictgo` with Go's noasm encoders, which the Rust encoders follow (see its manifest).
//!
//! With `MINLZ_DICTGO` set to a build of `_helpers/dictgo`, the live tests also check Rust's
//! blocks against Go's, and with `MINLZ_GO_CMD` set to a Go `cmd/mz` its streams with
//! dictionaries against Rust's.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use minlz::stream::{Error as StreamError, MtWriterBuilder, ReaderBuilder, WriterBuilder};
use minlz::{Dict, Level};

#[allow(dead_code)]
#[path = "../src/unzip.rs"]
mod unzip;

/// Block types the Rust decoders don't decode yet. The dictionary decoders remove theirs.
const DECODE_PENDING: &[u8] = &[];

/// Go levels at which the Rust dictionary encoders write Go's blocks byte for byte. The encoders
/// add theirs.
const IDENTICAL_LEVELS: &[i32] = &[-1, 1, 2, 3, 8, 4, 5, 6, 7, 9, 260, 261, 262];

struct Fixtures {
    files: HashMap<String, Vec<u8>>,
    manifest: String,
}

struct BlockFixture<'a> {
    dict: &'a str,
    input: &'a str,
    level: i32,
    block: &'a [u8],
}

impl Fixtures {
    fn load() -> Fixtures {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dict.zip");
        let z = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        let mut files: HashMap<String, Vec<u8>> = unzip::unzip(&z).into_iter().collect();
        let manifest = String::from_utf8(files.remove("manifest.txt").unwrap()).unwrap();
        Fixtures { files, manifest }
    }

    fn lines<'a>(&'a self, kind: &'a str) -> impl Iterator<Item = Vec<&'a str>> + 'a {
        self.manifest
            .lines()
            .filter(move |l| l.split_whitespace().next() == Some(kind))
            .map(|l| l.split_whitespace().skip(1).collect())
    }

    fn file(&self, name: &str) -> &[u8] {
        self.files
            .get(name)
            .unwrap_or_else(|| panic!("{name} not in the zip"))
    }

    fn dict(&self, name: &str) -> Dict {
        Dict::parse(self.file(&format!("dicts/{name}.mzd")))
            .unwrap_or_else(|e| panic!("dictionary {name}: {e}"))
    }

    fn input(&self, name: &str) -> &[u8] {
        self.file(&format!("inputs/{name}"))
    }

    fn blocks(&self) -> Vec<BlockFixture<'_>> {
        self.lines("block")
            .map(|f| {
                let &[dict, input, level, size, file] = &f[..] else {
                    panic!("block line {f:?}")
                };
                let block = self.file(file);
                assert_eq!(block.len().to_string(), size, "{file}: size");
                BlockFixture {
                    dict,
                    input,
                    level: level.parse().unwrap(),
                    block,
                }
            })
            .collect()
    }
}

/// The block type in the header of `block`, which starts with its indicator byte.
fn block_type(block: &[u8]) -> u8 {
    if block.len() < 2 {
        return 0;
    }
    let mut v = 0u64;
    for (i, &b) in block[1..].iter().take(5).enumerate() {
        v |= ((b & 0x7f) as u64) << (7 * i);
        if b < 0x80 {
            break;
        }
    }
    (v >> 24) as u8
}

/// Go's `%+v` of a `DictInfo`, as the manifest has it.
fn go_info(d: &Dict) -> String {
    let i = d.info();
    let opt = |v: Option<usize>| v.map_or(-1, |v| v as i64);
    let t = i.tables;
    format!(
        "{{ContentSize:{} RepeatPosition:{} PhraseEntries:{} PhraseBytes:{} Tables:[{} {} {} {} {}] CommentSize:{}}}",
        i.content_size,
        opt(i.repeat_position),
        opt(i.phrase_entries),
        opt(i.phrase_bytes),
        t[0],
        t[1],
        t[2],
        t[3],
        t[4],
        i.comment_size
    )
}

#[test]
fn dicts_parse() {
    let fx = Fixtures::load();
    let mut n = 0;
    for line in fx.manifest.lines().filter(|l| l.starts_with("dict ")) {
        let mut f = line.splitn(5, ' ').skip(1);
        let (name, id, size, info) = (
            f.next().unwrap(),
            f.next().unwrap(),
            f.next().unwrap(),
            f.next().unwrap(),
        );
        let d = fx.dict(name);
        assert_eq!(format!("{:016x}", d.id()), id, "{name}: ID");
        assert_eq!(d.as_bytes().len().to_string(), size, "{name}: size");
        assert_eq!(go_info(&d), info, "{name}: info");
        n += 1;
    }
    assert!(n >= 20, "only {n} dictionaries");
}

/// Every Go block decodes with `Dict::decode` and with a `DictDecoder` of its dictionary, which
/// decodes the blocks of the dictionary in turn.
#[test]
fn blocks_decode() {
    let fx = Fixtures::load();
    let mut dicts = HashMap::new();
    let (mut done, mut pending) = (0, 0);
    for b in fx.blocks() {
        if DECODE_PENDING.contains(&block_type(b.block)) {
            pending += 1;
            continue;
        }
        let (d, dec) = dicts.entry(b.dict).or_insert_with(|| {
            let d = fx.dict(b.dict);
            let dec = d.decoder();
            (d, dec)
        });
        let what = format!("{} {} L{}", b.dict, b.input, b.level);
        let mut out = Vec::new();
        d.decode(&mut out, b.block)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(out == fx.input(b.input), "{what}: output differs");
        let out = dec
            .decode(b.block)
            .unwrap_or_else(|e| panic!("{what}: DictDecoder: {e}"));
        assert!(
            out == fx.input(b.input),
            "{what}: DictDecoder: output differs"
        );
        done += 1;
    }
    eprintln!("decoded {done} blocks, {pending} of pending types");
}

#[test]
fn blocks_encode_as_go() {
    let fx = Fixtures::load();
    let mut dicts = HashMap::new();
    // Blocks checked by level and type.
    let mut checked = std::collections::BTreeMap::<i32, [usize; 6]>::new();
    for b in fx
        .blocks()
        .into_iter()
        .filter(|b| IDENTICAL_LEVELS.contains(&b.level))
    {
        let d = dicts.entry(b.dict).or_insert_with(|| fx.dict(b.dict));
        let mut out = Vec::new();
        d.encode(
            &mut out,
            fx.input(b.input),
            Level::try_from(b.level).unwrap(),
            None,
        )
        .unwrap();
        assert!(
            out == b.block,
            "{} {} L{}: differs from Go's block",
            b.dict,
            b.input,
            b.level
        );
        checked.entry(b.level).or_default()[block_type(b.block) as usize] += 1;
    }
    for (level, t) in &checked {
        eprintln!("L{level}: blocks as Go's by type: {t:?}");
    }
    let n: usize = checked.values().flatten().sum();
    let (t4, t5) = (
        checked.values().map(|t| t[4]).sum::<usize>(),
        checked.values().map(|t| t[5]).sum::<usize>(),
    );
    eprintln!("{n} blocks as Go's");
    assert!(n >= 763 && t4 >= 10 && t5 >= 30, "only {checked:?} blocks");
}

/// Every level encodes every input with every dictionary to a block that decodes.
#[test]
fn rust_blocks_roundtrip() {
    let fx = Fixtures::load();
    let names: Vec<&str> = fx.lines("dict").map(|f| f[0]).collect();
    let inputs: Vec<&str> = fx.lines("input").map(|f| f[0]).collect();
    let levels = fx
        .blocks()
        .iter()
        .map(|b| b.level)
        .collect::<std::collections::BTreeSet<_>>();
    for name in names {
        let d = fx.dict(name);
        for &input in &inputs {
            let src = fx.input(input);
            for &level in &levels {
                let mut enc = Vec::new();
                d.encode(&mut enc, src, Level::try_from(level).unwrap(), None)
                    .unwrap();
                if DECODE_PENDING.contains(&block_type(&enc)) {
                    reference_check(&d, &enc, src, &format!("{name} {input} L{level}"));
                    continue;
                }
                let mut out = Vec::new();
                d.decode(&mut out, &enc)
                    .unwrap_or_else(|e| panic!("{name} {input} L{level}: {e}"));
                assert!(out == src, "{name} {input} L{level}: output differs");
            }
        }
    }
}

/// Checks that the reference decoder decodes block, which d encoded, to src.
#[cfg(feature = "reference")]
fn reference_check(d: &Dict, block: &[u8], src: &[u8], name: &str) {
    let rd = minlz::reference::parse_dict(d.as_bytes()).unwrap();
    let out = minlz::reference::decode_block_dict(block, Some(&rd))
        .unwrap_or_else(|e| panic!("{name}: reference: {e}"));
    assert!(out == src, "{name}: the reference decodes another output");
}

#[cfg(not(feature = "reference"))]
fn reference_check(_: &Dict, _: &[u8], _: &[u8], _: &str) {}

/// Reports whether the SIMD block `block` of `d` selects a dictionary table: a record of mode 4-7,
/// but for mode 4 of the literals, their delta layout (`SPEC_DICT.md` 2.3).
#[cfg(feature = "reference")]
fn selects_dict_tables(d: &Dict, block: &[u8]) -> bool {
    use minlz::reference::{DictWalker, SimdWalker};
    struct W(bool);
    impl SimdWalker for W {
        fn entry(&mut self, stream: usize, mode: usize, _: usize, _: usize, _: usize) {
            self.0 |= mode >= 5 || mode == 4 && stream != 5;
        }
    }
    impl DictWalker for W {
        fn simd(&mut self) -> Option<&mut dyn SimdWalker> {
            Some(self)
        }
    }
    let rd = minlz::reference::parse_dict(d.as_bytes()).unwrap();
    let mut w = W(false);
    minlz::reference::walk_block_dict(block, Some(&rd), &mut w).unwrap();
    w.0
}

#[cfg(not(feature = "reference"))]
fn selects_dict_tables(_: &Dict, _: &[u8]) -> bool {
    false
}

/// The Go helper `_helpers/dictgo` built as a binary, from env `MINLZ_DICTGO`.
fn go_helper() -> Option<PathBuf> {
    std::env::var_os("MINLZ_DICTGO").map(PathBuf::from)
}

/// Runs the Go helper on files in a scratch directory.
struct GoDict {
    go: PathBuf,
    dir: PathBuf,
}

impl GoDict {
    fn new(go: PathBuf, tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("minlz-dictgo-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        GoDict { go, dir }
    }

    fn run(&self, args: &[&str]) {
        let st = std::process::Command::new(&self.go)
            .args(args)
            .status()
            .unwrap();
        assert!(st.success(), "dictgo {args:?}: {st}");
    }

    /// Returns Go's `Dict.Encode` of `src` with `dict` at Go's int `level`.
    fn encode(&self, dict: &Dict, src: &[u8], level: i32) -> Vec<u8> {
        let p = |n: &str| self.dir.join(n).to_str().unwrap().to_string();
        std::fs::write(p("d.mzd"), dict.as_bytes()).unwrap();
        std::fs::write(p("in.bin"), src).unwrap();
        self.run(&[
            "enc",
            "-dict",
            &p("d.mzd"),
            "-level",
            &level.to_string(),
            &p("in.bin"),
            &p("out.mzb"),
        ]);
        std::fs::read(p("out.mzb")).unwrap()
    }

    /// Returns `dict` without its phrase book and comment, with the ID of that (`dictgo strip`).
    fn strip(&self, dict: &Dict) -> Dict {
        let p = |n: &str| self.dir.join(n).to_str().unwrap().to_string();
        std::fs::write(p("d.mzd"), dict.as_bytes()).unwrap();
        self.run(&["strip", &p("d.mzd"), &p("out.mzd")]);
        Dict::parse(&std::fs::read(p("out.mzd")).unwrap()).unwrap()
    }

    /// Returns Go's `Dict.Decode` of `block` with `dict`.
    fn decode(&self, dict: &Dict, block: &[u8]) -> Vec<u8> {
        let p = |n: &str| self.dir.join(n).to_str().unwrap().to_string();
        std::fs::write(p("d.mzd"), dict.as_bytes()).unwrap();
        std::fs::write(p("in.mzb"), block).unwrap();
        self.run(&["dec", "-dict", &p("d.mzd"), &p("in.mzb"), &p("out.bin")]);
        std::fs::read(p("out.bin")).unwrap()
    }
}

/// Go decodes the blocks that Rust encodes.
#[test]
fn go_decodes_rust_blocks() {
    let Some(go) = go_helper() else {
        eprintln!("skip: set MINLZ_DICTGO to a build of _helpers/dictgo");
        return;
    };
    let go = GoDict::new(go, "dec");
    let fx = Fixtures::load();
    for name in ["c64k", "L2", "L6", "S5", "phrases"] {
        let d = fx.dict(name);
        for level in [-1, 1, 2, 3, 8, 4, 5, 6, 7, 9, 261] {
            let src = fx.input("rec16k");
            let mut enc = Vec::new();
            d.encode(&mut enc, src, Level::try_from(level).unwrap(), None)
                .unwrap();
            assert!(go.decode(&d, &enc) == src, "{name} L{level}");
        }
    }
}

/// n bytes of the words of the excerpt of Tom Sawyer in the repository's testdata, in an order of
/// a fixed random generator: text without the long repeats of the excerpt repeated.
fn sawyer_words(n: usize) -> Vec<u8> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/Mark.Twain-Tom.Sawyer.txt");
    let text = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let words: Vec<&[u8]> = text.split_inclusive(|&b| b == b' ').collect();
    let mut x = 0x2545_f491_4f6c_dd1d_u64;
    let mut b = Vec::with_capacity(n + 64);
    while b.len() < n {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        b.extend_from_slice(words[(x % words.len() as u64) as usize]);
    }
    b.truncate(n);
    b
}

/// n bytes of a few letters, which hold none of the entries of phrase books built for records.
fn letters(n: usize) -> Vec<u8> {
    const ALPHABET: &[u8] = b"aaabbcdef\x00\xff";
    let mut x = 9u64;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ALPHABET[(x % ALPHABET.len() as u64) as usize]
        })
        .collect()
}

/// n bytes of corpus from start, which it repeats from its beginning as needed.
fn cycled(corpus: &[u8], start: usize, n: usize) -> Vec<u8> {
    corpus.iter().cycle().skip(start).take(n).copied().collect()
}

/// Dictionaries with phrase books that Go builds from samples of corpus, with 16 KiB of content,
/// for levels: the classic levels that take entries, Fastest, Balanced, Smallest and Ultra, or the
/// SIMD levels, which all take entries. Those of the SIMD levels may have dictionary tables.
fn go_built(go: &GoDict, k: usize, corpus: &[u8], levels: &[i32]) -> Vec<Dict> {
    let p = |n: &str| go.dir.join(n).to_str().unwrap().to_string();
    let out = p(&format!("built{k}-{}", levels[0]));
    let list = levels
        .iter()
        .map(i32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let mut args = ["build", "-levels", &list, "-size", "16384", &out]
        .map(String::from)
        .to_vec();
    for (i, s) in corpus[..256 << 10].chunks(2 << 10).enumerate() {
        let f = p(&format!("sample{k}-{i}"));
        std::fs::write(&f, s).unwrap();
        args.push(f);
    }
    go.run(&args.iter().map(String::as_str).collect::<Vec<_>>());
    levels
        .iter()
        .map(|l| {
            Dict::parse(&std::fs::read(Path::new(&out).join(format!("L{l}.mzd"))).unwrap()).unwrap()
        })
        .collect()
}

/// Every level encodes blocks of 16 bytes to 4 MiB after content of 0, 300, 64 KiB with a repeat
/// position and 128 KiB, of JSON records or text, byte for byte as Go does with its noasm
/// encoders: every setup and size class they take by default. Blocks after content with a repeat
/// position start with its bytes, so they start with a repeat. The SIMD levels also encode the
/// records with the fixture dictionaries S5, S6 and S7 without their phrase books, whose
/// dictionary tables blocks select (`dictgo strip`). Every level also takes dictionaries with
/// phrase books, in blocks of type 5 at the classic levels and of type 4 at the SIMD levels: those
/// of the fixtures built for them (S5, S6 and S7 with theirs), the one without content, and some
/// that Go builds from the corpus, and a block whose first chunk has no entries. Large blocks at
/// Ultra and Smallest are slow without optimizations.
#[test]
fn rust_encodes_as_go_live() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let Some(go) = go_helper() else {
        eprintln!("skip: set MINLZ_DICTGO to a build of _helpers/dictgo (noasm)");
        return;
    };
    let fx = Fixtures::load();
    let corpora = [fx.input("stream").to_vec(), sawyer_words(600 << 10)];
    let tabled = ["S5", "S6", "S7"].map(|n| GoDict::new(go.clone(), "strip").strip(&fx.dict(n)));
    let builder = GoDict::new(go.clone(), "build");
    // The dictionaries with phrase books of each corpus, for the classic and the SIMD levels.
    let phrased: Vec<[Vec<Dict>; 2]> = corpora
        .iter()
        .enumerate()
        .map(|(k, corpus)| {
            let fixed = |names: &[&str]| names.iter().map(|n| fx.dict(n)).collect::<Vec<_>>();
            let mut classic = fixed(&["L1", "L2", "L3", "L8", "phrases"]);
            classic.extend(go_built(&builder, k, corpus, &[1, 2, 3, 8]));
            let mut simd = fixed(&["L4", "L5", "L6", "L7", "L9", "S5", "S6", "S7", "phrases"]);
            simd.extend(go_built(&builder, k, corpus, &[4, 5, 6, 7, 9]));
            [classic, simd]
        })
        .collect();
    const LEVELS: [i32; 13] = [-1, 1, 2, 3, 8, 4, 5, 6, 7, 9, 260, 261, 262];
    const SIZES: [usize; 19] = [
        16,
        17,
        64,
        65,
        100,
        1 << 10,
        4 << 10,
        16 << 10,
        (16 << 10) + 1,
        32 << 10,
        (32 << 10) + 1,
        60 << 10,
        64 << 10,
        (64 << 10) + 1,
        100 << 10,
        512 << 10,
        (512 << 10) + 1,
        1 << 20,
        4 << 20,
    ];
    let slow = cfg!(debug_assertions);
    // Blocks checked by level and block type, and SIMD blocks that select dictionary tables.
    let checked: [[AtomicUsize; 6]; LEVELS.len()] = Default::default();
    let tables = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for (i, level) in LEVELS.into_iter().enumerate() {
            let (go, fx, corpora, checked, tabled, phrased, tables) = (
                go.clone(),
                &fx,
                &corpora,
                &checked,
                &tabled,
                &phrased,
                &tables,
            );
            sc.spawn(move || {
                let go = GoDict::new(go, &format!("live{i}"));
                let simd = Level::try_from(level).unwrap().is_simd();
                // Encodes src with d as Go does, and counts the block.
                let check = |d: &Dict, src: &[u8], name: &str| {
                    let mut b = Vec::new();
                    d.encode(&mut b, src, Level::try_from(level).unwrap(), None)
                        .unwrap();
                    reference_check(d, &b, src, name);
                    let mut out = Vec::new();
                    d.decode(&mut out, &b).unwrap();
                    assert!(out == src, "{name}: the block decodes to other bytes");
                    let want = go.encode(d, src, level);
                    assert!(
                        b == want,
                        "{name}: {} bytes, Go {}, first difference at {}",
                        b.len(),
                        want.len(),
                        b.iter().zip(&want).take_while(|(a, b)| a == b).count()
                    );
                    let t = block_type(&b);
                    checked[i][t as usize].fetch_add(1, Relaxed);
                    if (t == 2 || t == 4) && selects_dict_tables(d, &b) {
                        tables.fetch_add(1, Relaxed);
                    }
                };
                for (k, corpus) in corpora.iter().enumerate() {
                    let content = |n| &corpus[..n];
                    let mut dicts = vec![
                        (Dict::from_content(content(0), None).unwrap(), None),
                        (
                            Dict::from_content(content(300), Some(280)).unwrap(),
                            Some(280),
                        ),
                        (
                            Dict::from_content(content(64 << 10), Some(60000)).unwrap(),
                            Some(60000),
                        ),
                        (Dict::from_content(content(128 << 10), None).unwrap(), None),
                    ];
                    if simd && k == 0 {
                        dicts.extend(tabled.iter().map(|d| (d.clone(), None)));
                    }
                    let phrased = &phrased[k][usize::from(simd)];
                    dicts.extend(phrased.iter().map(|d| (d.clone(), None)));
                    for (d, rp) in &dicts {
                        let cs = d.content_size();
                        for n in SIZES {
                            let max = match level {
                                8 | 9 if slow => 64 << 10,
                                8 | 9 => 1 << 20,
                                3 | 7 if slow => 1 << 20,
                                _ => 4 << 20,
                            };
                            if n > max {
                                continue;
                            }
                            let src = cycled(corpus, rp.unwrap_or(cs + 1000), n);
                            let name = format!(
                                "corpus {k}, dictionary {:016x}, content {cs}, {n} bytes, L{level}",
                                d.id()
                            );
                            check(d, &src, &name);
                        }
                    }
                }
                // A block whose first chunk of operations has no entries, and whose second has:
                // its token tables before the first entry get the form of type 4.
                if simd && !(slow && level == 9) {
                    let src = [&letters(512 << 10)[..], fx.input("rec64k")].concat();
                    for name in ["phrases", "L6"] {
                        check(
                            &fx.dict(name),
                            &src,
                            &format!("two chunks, {name}, L{level}"),
                        );
                    }
                }
            });
        }
    });
    let mut total = 0;
    for (level, c) in LEVELS.iter().zip(&checked) {
        let c = c.each_ref().map(|n| n.load(Relaxed));
        eprintln!(
            "L{level}: {} blocks as Go's, by type {c:?}",
            c.iter().sum::<usize>()
        );
        total += c.iter().sum::<usize>();
        let (own, other) = if Level::try_from(*level).unwrap().is_simd() {
            assert!(c[4] > c[0] / 2, "L{level}: {} of type 4", c[4]);
            (c[2] + c[4], c[0] + c[1] + c[3])
        } else {
            assert!(
                *level == -1 || c[5] > c[0] / 2,
                "L{level}: {} of type 5",
                c[5]
            );
            (c[3] + c[5], c[0] + c[1] + c[2])
        };
        assert!(
            own > other,
            "L{level}: {own} blocks of the dictionary types, {other} others"
        );
    }
    let tables = tables.into_inner();
    eprintln!("{total} blocks as Go's, {tables} of type 2 or 4 with dictionary tables");
    assert!(
        tables > 0 || cfg!(not(feature = "reference")),
        "no block selects dictionary tables"
    );
}

/// The block types of the data chunks of `stream`.
fn stream_block_types(stream: &[u8]) -> Vec<u8> {
    let mut types = Vec::new();
    let mut b = stream;
    while b.len() >= 4 {
        let n = b[1] as usize | (b[2] as usize) << 8 | (b[3] as usize) << 16;
        let at = match b[0] {
            0x02 | 0x03 => Some(4 + 4),
            0x10 => Some(4 + 8),
            _ => None,
        };
        if let Some(at) = at {
            // The header varint of the block; block_type reads it after an indicator byte.
            types.push(block_type(&b[at - 1..]));
        }
        b = &b[4 + n..];
    }
    types
}

fn read_all(stream: &[u8], dicts: &[Dict]) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut r = ReaderBuilder::new()
        .dicts(dicts.iter().cloned())
        .build(stream)?;
    let mut out = Vec::new();
    r.read_to_end(&mut out)?;
    Ok(out)
}

/// Checks that `stream` decodes to `want` with `dicts`: with Read, decode_concurrent and a skip.
fn check_stream(name: &str, stream: &[u8], want: &[u8], dicts: &[Dict]) {
    use std::io::Read;
    let got = read_all(stream, dicts).unwrap_or_else(|e| panic!("{name}: Read: {e}"));
    assert!(got == want, "{name}: Read");
    let r = || {
        ReaderBuilder::new()
            .dicts(dicts.iter().cloned())
            .build(stream)
            .unwrap()
    };
    // wasm32-wasip1 has no threads for decode_concurrent.
    if !cfg!(target_arch = "wasm32") {
        let mut got = Vec::new();
        r().decode_concurrent(&mut got, 4)
            .unwrap_or_else(|e| panic!("{name}: decode_concurrent: {e}"));
        assert!(got == want, "{name}: decode_concurrent");
    }
    let off = want.len() / 3;
    let mut rs = r();
    rs.skip(off as u64)
        .unwrap_or_else(|e| panic!("{name}: skip: {e}"));
    let mut rest = Vec::new();
    rs.read_to_end(&mut rest)
        .unwrap_or_else(|e| panic!("{name}: read after skip: {e}"));
    assert!(rest == want[off..], "{name}: skip");
}

/// Reports whether `e` is a missing dictionary with ID `id`.
fn is_missing(e: &std::io::Error, id: u64) -> bool {
    e.kind() == std::io::ErrorKind::NotFound
        && matches!(
            e.get_ref().and_then(|i| i.downcast_ref::<StreamError>()),
            Some(&StreamError::DictMissing(m)) if m == id
        )
}

/// Go's streams decode with the dictionaries the manifest names, and stop at the 0x22 chunk with
/// the ID of the missing one without them. Streams that embed their dictionaries need none.
#[test]
fn streams_decode() {
    let fx = Fixtures::load();
    let (mut done, mut pending, mut types) = (0, 0, [0; 6]);
    for f in fx.lines("stream") {
        let &[file, inputs, dicts] = &f[..] else {
            panic!("stream line {f:?}")
        };
        let stream = fx.file(file);
        let bt = stream_block_types(stream);
        if bt.iter().any(|t| DECODE_PENDING.contains(t)) {
            pending += 1;
            continue;
        }
        bt.iter().for_each(|&t| types[t as usize] += 1);
        let want: Vec<u8> = inputs
            .split('+')
            .flat_map(|i| fx.input(i).to_vec())
            .collect();
        let ds: Vec<Dict> = match dicts {
            "-" => Vec::new(),
            names => names.split(',').map(|n| fx.dict(n)).collect(),
        };
        check_stream(file, stream, &want, &ds);
        if let Some(d) = ds.first() {
            let e = read_all(stream, &[]).unwrap_err();
            assert!(is_missing(&e, d.id()), "{file}: {e}");
            if !cfg!(target_arch = "wasm32") {
                let e = ReaderBuilder::new()
                    .build(stream)
                    .unwrap()
                    .decode_concurrent(std::io::sink(), 2)
                    .unwrap_err();
                assert!(is_missing(&e, d.id()), "{file}: decode_concurrent: {e}");
            }
            let e = ReaderBuilder::new()
                .build(stream)
                .unwrap()
                .skip(1 << 40)
                .unwrap_err();
            assert!(is_missing(&e, d.id()), "{file}: skip: {e}");
        }
        done += 1;
    }
    eprintln!("decoded {done} streams with blocks of types {types:?}, {pending} pending");
    assert!(done + pending >= 5);
}

/// Runs Go's `cmd/mz` with `args` and `input` on stdin, and returns stdout.
fn go_mz(go: &str, args: &[&str], input: &[u8]) -> Vec<u8> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new(go)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn go mz");
    let mut stdin = child.stdin.take().unwrap();
    let input = input.to_vec();
    let feed = std::thread::spawn(move || stdin.write_all(&input));
    let out = child.wait_with_output().expect("wait");
    let fed = feed.join().unwrap();
    assert!(
        out.status.success(),
        "go mz {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    fed.unwrap();
    out.stdout
}

/// Streams with dictionaries between Rust and Go `cmd/mz` (`MINLZ_GO_CMD`, with `-dict` and
/// `-dict.id`): Go's streams, embedded and by ID, classic and SIMD, decode in Rust, and Rust's,
/// from both writers, decode in Go.
#[test]
fn go_mz_dict_streams() {
    let Ok(go) = std::env::var("MINLZ_GO_CMD") else {
        eprintln!("skip: set MINLZ_GO_CMD to a Go cmd/mz with -dict");
        return;
    };
    let fx = Fixtures::load();
    let dir = std::env::temp_dir().join(format!("minlz-dictstream-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let data = fx.input("stream");
    let mut types = [0; 6];
    for name in ["c64k", "L2", "S5", "comment"] {
        let d = fx.dict(name);
        let path = dir.join(format!("{name}.mzd"));
        std::fs::write(&path, d.as_bytes()).unwrap();
        let path = path.to_str().unwrap();
        for by_id in [false, true] {
            let app: &[Dict] = if by_id { std::slice::from_ref(&d) } else { &[] };
            // Without compression the streams are the same, their 0x41 indexes included: the
            // identifier, the dictionary chunk, the blocks of the block size less the content.
            let mut args = vec!["c", "-c", "-0", "-bs=256K", "-cpu=1", "-dict", path];
            if by_id {
                args.push("-dict.id");
            }
            let go_stored = go_mz(&go, &[&args[..], &["-"]].concat(), data);
            let b = WriterBuilder::new().block_size(256 << 10).uncompressed();
            let b = if by_id {
                b.dict_by_id(d.clone())
            } else {
                b.dict(d.clone())
            };
            let mut w = b.append_index().build(Vec::new()).unwrap();
            std::io::Write::write_all(&mut w, data).unwrap();
            let stored = w.finish().unwrap();
            let at = stored
                .iter()
                .zip(&go_stored)
                .take_while(|(a, b)| a == b)
                .count();
            assert!(
                stored == go_stored,
                "{name} by ID {by_id}: stored stream differs from Go's at {at} of {}/{}: {:x?} {:x?}",
                stored.len(),
                go_stored.len(),
                &stored[at.saturating_sub(4)..(at + 16).min(stored.len())],
                &go_stored[at.saturating_sub(4)..(at + 16).min(go_stored.len())]
            );
            // Go writes, Rust reads.
            for level in [
                &["-classic", "-2"][..],
                &["-1"],
                &["-3"],
                &["-classic", "-3"],
            ] {
                let mut args = vec!["c", "-c", "-bs=256K", "-dict", path];
                if by_id {
                    args.push("-dict.id");
                }
                args.extend_from_slice(level);
                for cpu in ["-cpu=1", "-cpu=4"] {
                    let s = go_mz(&go, &[&args[..], &[cpu, "-"]].concat(), data);
                    stream_block_types(&s)
                        .iter()
                        .for_each(|&t| types[t as usize] += 1);
                    let tag = format!("{name} by ID {by_id} {level:?} {cpu}");
                    check_stream(&tag, &s, data, app);
                    if by_id {
                        assert!(is_missing(&read_all(&s, &[]).unwrap_err(), d.id()), "{tag}");
                    }
                }
            }
            // Rust writes, Go reads.
            let mut dargs = vec!["d", "-c"];
            if by_id {
                dargs.extend_from_slice(&["-dict", path]);
            }
            dargs.push("-");
            for level in [Level::Balanced, Level::BalancedSimd] {
                let st = {
                    use std::io::Write;
                    let b = WriterBuilder::new().block_size(256 << 10).level(level);
                    let b = if by_id {
                        b.dict_by_id(d.clone())
                    } else {
                        b.dict(d.clone())
                    };
                    let mut w = b.append_index().build(Vec::new()).unwrap();
                    w.write_all(data).unwrap();
                    w.finish().unwrap()
                };
                let mt = {
                    use std::io::Write;
                    let b = MtWriterBuilder::new()
                        .block_size(256 << 10)
                        .level(level)
                        .concurrency(3);
                    let b = if by_id {
                        b.dict_by_id(d.clone())
                    } else {
                        b.dict(d.clone())
                    };
                    let mut w = b.build(Vec::new()).unwrap();
                    w.write_all(data).unwrap();
                    w.finish().unwrap()
                };
                for (w, s) in [("Writer", st), ("MtWriter", mt)] {
                    let got = go_mz(&go, &dargs, &s);
                    assert!(got == data, "{name} by ID {by_id} {level:?} {w}: Go");
                }
            }
        }
    }
    assert!(
        types[2..].iter().all(|&n| n > 0),
        "Go's blocks of types 0-5: {types:?}"
    );
}
