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
//! blocks against Go's.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use minlz::{Dict, Level};

#[allow(dead_code)]
#[path = "../src/unzip.rs"]
mod unzip;

/// Block types the Rust decoders don't decode yet. The dictionary decoders remove theirs.
const DECODE_PENDING: &[u8] = &[];

/// Go levels at which the Rust dictionary encoders write Go's blocks byte for byte. The encoders
/// add theirs.
const IDENTICAL_LEVELS: &[i32] = &[-1, 1, 2, 3, 8];

/// Reports whether Go's blocks at level take entries of a phrase book, if the dictionary has one
/// (Go's `usesPhrases`): blocks of types 4 and 5, which the Rust encoders don't write yet. Every
/// level but SuperFast takes them. The encoders of types 4 and 5 remove this.
fn takes_entries(d: &Dict, level: i32) -> bool {
    d.info().phrase_entries.is_some() && level != -1
}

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
        let d = dicts.entry(b.dict).or_insert_with(|| fx.dict(b.dict));
        let mut out = Vec::new();
        d.decode(&mut out, b.block)
            .unwrap_or_else(|e| panic!("{} {} L{}: {e}", b.dict, b.input, b.level));
        assert!(
            out == fx.input(b.input),
            "{} {} L{}: output differs",
            b.dict,
            b.input,
            b.level
        );
        done += 1;
    }
    eprintln!("decoded {done} blocks, {pending} of pending types");
}

#[test]
fn blocks_encode_as_go() {
    let fx = Fixtures::load();
    let mut dicts = HashMap::new();
    let (mut checked, mut pending) = (0, 0);
    for b in fx
        .blocks()
        .into_iter()
        .filter(|b| IDENTICAL_LEVELS.contains(&b.level))
    {
        let d = dicts.entry(b.dict).or_insert_with(|| fx.dict(b.dict));
        if takes_entries(d, b.level) {
            pending += 1;
            continue;
        }
        let mut out = Vec::new();
        d.encode(
            &mut out,
            fx.input(b.input),
            Level::try_from(b.level).unwrap(),
        )
        .unwrap();
        assert!(
            out == b.block,
            "{} {} L{}: differs from Go's block",
            b.dict,
            b.input,
            b.level
        );
        checked += 1;
    }
    eprintln!("{checked} blocks as Go's, {pending} with entries pending");
    assert!(checked >= 200, "only {checked} blocks");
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
                d.encode(&mut enc, src, Level::try_from(level).unwrap())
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
            d.encode(&mut enc, src, Level::try_from(level).unwrap())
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

/// n bytes of corpus from start, which it repeats from its beginning as needed.
fn cycled(corpus: &[u8], start: usize, n: usize) -> Vec<u8> {
    corpus.iter().cycle().skip(start).take(n).copied().collect()
}

/// The classic levels encode blocks of 16 bytes to 4 MiB after content of 0, 300, 64 KiB with a
/// repeat position and 128 KiB, of JSON records or text, byte for byte as Go does with its
/// noasm encoders: every setup and size class they take by default. Blocks after content with a
/// repeat position start with its bytes, so they start with a repeat. Large blocks at Ultra and
/// Smallest are slow without optimizations.
#[test]
fn rust_encodes_as_go_live() {
    let Some(go) = go_helper() else {
        eprintln!("skip: set MINLZ_DICTGO to a build of _helpers/dictgo (noasm)");
        return;
    };
    let fx = Fixtures::load();
    let corpora = [fx.input("stream").to_vec(), sawyer_words(600 << 10)];
    const SIZES: [usize; 17] = [
        16,
        17,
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
    // Blocks checked by type: 0 or 1 (stored or without the dictionary), 3.
    let checked = [0; 2].map(std::sync::atomic::AtomicUsize::new);
    std::thread::scope(|sc| {
        for (i, level) in [-1, 1, 2, 3, 8].into_iter().enumerate() {
            let (go, corpora, checked) = (go.clone(), &corpora, &checked);
            sc.spawn(move || {
                let go = GoDict::new(go, &format!("live{i}"));
                for (k, corpus) in corpora.iter().enumerate() {
                    let content = |n| &corpus[..n];
                    let dicts = [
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
                    for (d, rp) in &dicts {
                        let cs = d.content_size();
                        for n in SIZES {
                            let max = match level {
                                8 if slow => 64 << 10,
                                8 => 1 << 20,
                                3 if slow => 1 << 20,
                                _ => 4 << 20,
                            };
                            if n > max {
                                continue;
                            }
                            let src = cycled(corpus, rp.unwrap_or(cs + 1000), n);
                            let mut b = Vec::new();
                            d.encode(&mut b, &src, minlz::Level::try_from(level).unwrap())
                                .unwrap();
                            let name = format!("corpus {k}, content {cs}, {n} bytes, L{level}");
                            reference_check(d, &b, &src, &name);
                            let mut out = Vec::new();
                            d.decode(&mut out, &b).unwrap();
                            assert!(out == src, "{name}: the block decodes to other bytes");
                            let want = go.encode(d, &src, level);
                            assert!(
                                b == want,
                                "{name}: {} bytes, Go {}, first difference at {}",
                                b.len(),
                                want.len(),
                                b.iter().zip(&want).take_while(|(a, b)| a == b).count()
                            );
                            checked[usize::from(block_type(&b) == 3)]
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    let [plain, t3] = checked.map(|n| n.into_inner());
    eprintln!("{} blocks as Go's, {t3} of type 3", plain + t3);
    assert!(t3 > plain, "{t3} blocks of type 3, {plain} others");
}
