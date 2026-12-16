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

//! The dictionary builder against Go's `BuildDicts` and `BuildStreamDicts`.
//! `tests/fixtures/dict_build.txt` holds what Go built for the cases below; with
//! `MINLZ_DICTGO` set to a build of `_helpers/dictgo`, `go_builds_same` builds them with Go too and
//! compares the dictionaries byte for byte, and the ignored `write_vectors` rewrites the file.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use minlz::Level;
use minlz::dict::{DictBuild, DictBuilder};

#[allow(dead_code)]
#[path = "../src/unzip.rs"]
mod unzip;

const VECTORS: &str = "tests/fixtures/dict_build.txt";

/// Returns the line of a build of the vector file without what Rust reports otherwise than Go: the
/// size of the test samples without a dictionary at Fastest, where Rust's encoder takes a smaller
/// table for blocks of up to 2 KiB than Go's encoder without assembly.
fn masked(line: &str) -> String {
    let mut f: Vec<&str> = line.split(' ').collect();
    if f[2] == (Level::Fastest as i32).to_string() {
        f[5] = "-";
    }
    f.join(" ")
}

const ALL: [Level; 13] = [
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
    Level::SuperFastSimdDelta,
    Level::FastestSimdDelta,
    Level::BalancedSimdDelta,
];

const SIMD: [Level; 8] = [
    Level::SuperFastSimd,
    Level::FastestSimd,
    Level::BalancedSimd,
    Level::SmallestSimd,
    Level::UltraSimd,
    Level::SuperFastSimdDelta,
    Level::FastestSimdDelta,
    Level::BalancedSimdDelta,
];

const SOME: [Level; 5] = [
    Level::SuperFast,
    Level::Balanced,
    Level::Smallest,
    Level::FastestSimd,
    Level::SmallestSimd,
];

enum Input {
    Samples(Vec<Vec<u8>>),
    /// A stream and its block size.
    Stream(Vec<u8>, usize),
}

struct Case {
    name: &'static str,
    input: Input,
    levels: &'static [Level],
    content: usize,
    efforts: &'static [usize],
    opts: Opts,
}

/// The options of a case, unset for the defaults.
#[derive(Clone, Copy, Default)]
struct Opts {
    memory: Option<u64>,
    phrases: Option<usize>,
    tables: Option<usize>,
    share: Option<f64>,
    phrase_size: Option<usize>,
    any_level: bool,
    whole: bool,
}

/// Without phrase books and tables.
const NONE: Opts = Opts {
    memory: None,
    phrases: Some(0),
    tables: Some(0),
    share: None,
    phrase_size: None,
    any_level: false,
    whole: false,
};

const CLASSIC: [Level; 5] = [
    Level::SuperFast,
    Level::Fastest,
    Level::Balanced,
    Level::Smallest,
    Level::Ultra,
];

/// xorshift64*, as `_helpers/dictgo` generates inputs.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545f4914f6cdd1d)
    }
}

/// Returns n records of a fixed binary layout with fields from small sets, of uneven sizes.
fn binary_records(seed: u64, n: usize) -> Vec<Vec<u8>> {
    let mut r = Rng(seed);
    let names = [
        &b"sensor-a"[..],
        b"pump",
        b"valve-17",
        b"inlet",
        b"boiler/main",
        b"fan",
    ];
    (0..n)
        .map(|_| {
            let mut b = Vec::new();
            for _ in 0..1 + r.next() % 12 {
                b.extend_from_slice(&(r.next() % 5000).to_le_bytes()[..4]);
                b.extend_from_slice(&[(r.next() % 7) as u8, 0, 0x7f]);
                let name = names[(r.next() % names.len() as u64) as usize];
                b.push(name.len() as u8);
                b.extend_from_slice(name);
                b.extend_from_slice(&(r.next() % 100_000).to_le_bytes()[..3]);
            }
            b
        })
        .collect()
}

fn repo_file(path: &str) -> Vec<u8> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn cases() -> Vec<Case> {
    let zip = unzip::unzip(&repo_file("tests/fixtures/dict.zip"));
    let records = zip.into_iter().find(|f| f.0 == "inputs/stream").unwrap().1;
    let lines: Vec<&[u8]> = records.split_inclusive(|&b| b == b'\n').collect();
    let rec8 = || lines.chunks(8).map(|c| c.concat()).collect();
    let text = repo_file("../../testdata/Mark.Twain-Tom.Sawyer.txt");
    let mut uneven = binary_records(3, 3);
    uneven[0].resize(1 << 10, 1);
    uneven[1].resize(1 << 10, 2);
    uneven[2].resize(8 << 10, 3);
    vec![
        Case {
            name: "records",
            input: Input::Samples(rec8()),
            levels: &ALL,
            content: 4 << 10,
            efforts: &[1, 3],
            opts: NONE,
        },
        Case {
            name: "records-stream",
            input: Input::Stream(records.clone(), (16 << 10) + (4 << 10)),
            levels: &ALL,
            content: 4 << 10,
            efforts: &[1, 3],
            opts: NONE,
        },
        Case {
            name: "text",
            input: Input::Samples(text.chunks(256).map(<[u8]>::to_vec).collect()),
            levels: &SOME,
            content: 1 << 10,
            efforts: &[1, 3],
            opts: Opts {
                memory: Some(8 << 10),
                ..NONE
            },
        },
        Case {
            name: "tiny-stream",
            input: Input::Stream(records.clone(), (1 << 10) + 40),
            levels: &SOME,
            content: 1 << 10,
            efforts: &[1, 3],
            opts: Opts {
                memory: Some(64 << 10),
                ..NONE
            },
        },
        Case {
            name: "binary",
            input: Input::Samples(binary_records(1, 300)),
            levels: &SOME,
            content: 2 << 10,
            efforts: &[1, 3],
            opts: NONE,
        },
        Case {
            name: "uneven",
            input: Input::Samples(uneven),
            levels: &SOME,
            content: 64,
            efforts: &[1, 3],
            opts: Opts {
                memory: Some(2 << 10),
                ..NONE
            },
        },
        Case {
            name: "min-content",
            input: Input::Samples(lines.chunks(4).take(64).map(|c| c.concat()).collect()),
            levels: &[Level::Fastest, Level::FastestSimd],
            content: 64,
            efforts: &[1, 3],
            opts: NONE,
        },
        // Phrase books at the classic levels, and pass 2 with them.
        Case {
            name: "phrases",
            input: Input::Samples(rec8()),
            levels: &CLASSIC,
            content: 4 << 10,
            efforts: &[1, 2, 3],
            opts: Opts::default(),
        },
        Case {
            name: "phrases-stream",
            input: Input::Stream(records.clone(), (16 << 10) + (4 << 10)),
            levels: &CLASSIC,
            content: 4 << 10,
            efforts: &[1, 3],
            opts: Opts::default(),
        },
        Case {
            name: "phrases-binary",
            input: Input::Samples(binary_records(1, 300)),
            levels: &CLASSIC,
            content: 2 << 10,
            efforts: &[3],
            opts: Opts::default(),
        },
        // Pass 2 replaces content that Smallest and Ultra read rarely.
        Case {
            name: "refill",
            input: Input::Samples(records.chunks(512).map(<[u8]>::to_vec).collect()),
            levels: &[Level::Fastest, Level::Smallest, Level::Ultra],
            content: 32 << 10,
            efforts: &[1, 3],
            opts: NONE,
        },
        Case {
            name: "refill-stream",
            input: Input::Stream(records.clone(), (8 << 10) + (32 << 10)),
            levels: &[Level::Balanced, Level::Smallest, Level::Ultra],
            content: 32 << 10,
            efforts: &[1, 3],
            opts: Opts::default(),
        },
        // The trimming options.
        Case {
            name: "share",
            input: Input::Samples(rec8()),
            levels: &[Level::Fastest, Level::Balanced, Level::Smallest],
            content: 4 << 10,
            efforts: &[1],
            opts: Opts {
                share: Some(0.001),
                ..Opts::default()
            },
        },
        Case {
            name: "size",
            input: Input::Samples(rec8()),
            levels: &[Level::Fastest, Level::Balanced, Level::Smallest],
            content: 4 << 10,
            efforts: &[1],
            opts: Opts {
                phrase_size: Some(2000),
                ..Opts::default()
            },
        },
        Case {
            name: "any-level",
            input: Input::Samples(rec8()),
            levels: &[Level::Fastest, Level::Balanced, Level::Smallest],
            content: 4 << 10,
            efforts: &[1],
            opts: Opts {
                any_level: true,
                share: Some(0.0005),
                ..Opts::default()
            },
        },
        // The size limit cuts the entries of Smallest at Fastest, after the level's own.
        Case {
            name: "any-level-size",
            input: Input::Samples(rec8()),
            levels: &[Level::Fastest, Level::Balanced],
            content: 4 << 10,
            efforts: &[1, 2],
            opts: Opts {
                any_level: true,
                phrase_size: Some(4000),
                ..Opts::default()
            },
        },
        // Phrase books and tables at the SIMD levels.
        Case {
            name: "simd",
            input: Input::Samples(rec8()),
            levels: &SIMD,
            content: 4 << 10,
            efforts: &[1, 3],
            opts: Opts::default(),
        },
        Case {
            name: "simd-stream",
            input: Input::Stream(records.clone(), (16 << 10) + (4 << 10)),
            levels: &[
                Level::SuperFastSimd,
                Level::FastestSimd,
                Level::SmallestSimd,
                Level::UltraSimd,
            ],
            content: 4 << 10,
            efforts: &[3],
            opts: Opts::default(),
        },
        Case {
            name: "simd-refill",
            input: Input::Samples(records.chunks(512).map(<[u8]>::to_vec).collect()),
            levels: &[Level::BalancedSimd, Level::SmallestSimd],
            content: 32 << 10,
            efforts: &[3],
            opts: Opts::default(),
        },
        Case {
            name: "tables",
            input: Input::Samples(binary_records(1, 300)),
            levels: &[Level::FastestSimd, Level::BalancedSimdDelta],
            content: 2 << 10,
            efforts: &[1],
            opts: Opts {
                phrases: Some(0),
                tables: Some(2),
                ..Opts::default()
            },
        },
        Case {
            name: "few-phrases",
            input: Input::Samples(rec8()),
            levels: &[Level::Balanced, Level::Ultra],
            content: 4 << 10,
            efforts: &[3],
            opts: Opts {
                phrases: Some(100),
                ..Opts::default()
            },
        },
        // Fitted to the whole input, which each choice encodes: the samples beyond the memory too.
        Case {
            name: "whole",
            input: Input::Samples(rec8().into_iter().take(64).collect()),
            levels: &[Level::Fastest, Level::Smallest, Level::BalancedSimd],
            content: 4 << 10,
            efforts: &[1, 3],
            opts: Opts {
                memory: Some(64 << 10),
                whole: true,
                ..Opts::default()
            },
        },
        Case {
            name: "whole-stream",
            input: Input::Stream(records[..128 << 10].to_vec(), (16 << 10) + (4 << 10)),
            levels: &[Level::Balanced, Level::Ultra, Level::FastestSimd],
            content: 4 << 10,
            efforts: &[1, 3],
            opts: Opts {
                any_level: true,
                whole: true,
                ..Opts::default()
            },
        },
        // The share and the size limit, where the stored bytes count the entries of Smallest.
        Case {
            name: "whole-trim",
            input: Input::Samples(rec8().into_iter().take(64).collect()),
            levels: &[Level::Fastest, Level::FastestSimd],
            content: 4 << 10,
            efforts: &[2],
            opts: Opts {
                share: Some(0.0005),
                phrase_size: Some(4000),
                any_level: true,
                whole: true,
                ..Opts::default()
            },
        },
        // refine_keyed and the levels with phrase tables count the bytes of the phrase book.
        Case {
            name: "whole-keyed",
            input: Input::Stream(text.clone(), (1 << 10) + (1 << 10)),
            levels: &[Level::Fastest, Level::Balanced, Level::FastestSimd],
            content: 1 << 10,
            efforts: &[1],
            opts: Opts {
                any_level: true,
                whole: true,
                ..Opts::default()
            },
        },
        // Whether trim keeps the entries that a share leaves counts the bytes of the phrase book.
        Case {
            name: "whole-share",
            input: Input::Stream(text.clone(), (1 << 10) + (1 << 10)),
            levels: &[Level::Smallest, Level::SmallestSimd],
            content: 1 << 10,
            efforts: &[1],
            opts: Opts {
                share: Some(0.0005),
                whole: true,
                ..Opts::default()
            },
        },
        // Refill counts the bytes of the content.
        Case {
            name: "whole-refill",
            input: Input::Stream(records.clone(), (8 << 10) + (32 << 10)),
            levels: &[Level::Balanced],
            content: 32 << 10,
            efforts: &[3],
            opts: Opts {
                whole: true,
                ..Opts::default()
            },
        },
    ]
}

/// The line of the vector file of a build: the case, the effort, Go's level, the ID, the size of
/// the dictionary, and the fields of `DictBuild` from `without` on, as `dictgo` prints them.
fn line(case: &str, effort: usize, b: &DictBuild) -> String {
    format!(
        "{case} {effort} {} {:016x} {} {} {} {} {} {} {} {} {} {} {} {}",
        b.level as i32,
        b.dict.id(),
        b.dict.as_bytes().len(),
        b.size_without,
        b.size_content,
        b.size_phrases,
        b.size,
        b.stored_content,
        b.stored_phrases,
        b.stored_tables,
        b.train_samples,
        b.test_samples,
        b.train_bytes,
        b.test_bytes
    )
}

fn rust_builds(c: &Case, effort: usize, concurrency: usize) -> Vec<DictBuild> {
    let o = c.opts;
    let mut b = DictBuilder::new(c.levels)
        .max_content_size(c.content)
        .effort(effort)
        .concurrency(concurrency)
        .phrases_any_level(o.any_level)
        .whole_input(o.whole);
    if let Some(m) = o.memory {
        b = b.memory(m);
    }
    if let Some(n) = o.phrases {
        b = b.max_phrases(n);
    }
    if let Some(n) = o.tables {
        b = b.max_tables(n);
    }
    if let Some(s) = o.share {
        b = b.min_phrase_share(s);
    }
    if let Some(n) = o.phrase_size {
        b = b.max_phrase_book_size(n);
    }
    match &c.input {
        Input::Samples(s) => b.build(s),
        Input::Stream(s, bs) => b.build_stream(s, s.len() as u64, *bs),
    }
    .unwrap_or_else(|e| panic!("{}: {e}", c.name))
}

/// Builds the case with Go at `effort`, and returns the lines of its builds and its dictionaries.
fn go_builds(go: &Path, dir: &Path, c: &Case, effort: usize) -> Vec<(String, Vec<u8>)> {
    let levels: Vec<String> = c.levels.iter().map(|&l| (l as i32).to_string()).collect();
    let out = dir.join(format!("{}-{effort}", c.name));
    let mut cmd = Command::new(go);
    let input = dir.join(c.name);
    match &c.input {
        Input::Samples(s) => {
            let mut pack = Vec::new();
            for s in s {
                let mut n = s.len() as u64;
                while n >= 0x80 {
                    pack.push(n as u8 | 0x80);
                    n >>= 7;
                }
                pack.push(n as u8);
                pack.extend_from_slice(s);
            }
            std::fs::write(&input, pack).unwrap();
            cmd.args(["build", "-pack"]);
        }
        Input::Stream(s, bs) => {
            std::fs::write(&input, s).unwrap();
            cmd.args(["buildstream", "-bs", &bs.to_string()]);
        }
    }
    cmd.args(["-levels", &levels.join(",")]).args([
        "-size",
        &c.content.to_string(),
        "-effort",
        &effort.to_string(),
    ]);
    let o = c.opts;
    if let Some(m) = o.memory {
        cmd.args(["-memory", &m.to_string()]);
    }
    if let Some(n) = o.phrases {
        cmd.args(["-phrases", &n.to_string()]);
    }
    if let Some(n) = o.tables {
        cmd.args(["-tables", &n.to_string()]);
    }
    if let Some(s) = o.share {
        cmd.args(["-share", &s.to_string()]);
    }
    if let Some(n) = o.phrase_size {
        cmd.args(["-phrasesize", &n.to_string()]);
    }
    if o.any_level {
        cmd.arg("-anylevel");
    }
    if o.whole {
        cmd.arg("-whole");
    }
    let res = cmd.arg(&out).arg(&input).output().unwrap();
    assert!(
        res.status.success(),
        "dictgo {}: {}",
        c.name,
        String::from_utf8_lossy(&res.stderr)
    );
    let stdout = String::from_utf8(res.stdout).unwrap();
    stdout
        .lines()
        .filter_map(|l| l.strip_prefix("fields "))
        .map(|f| {
            let level = f.split(' ').next().unwrap();
            let dict = std::fs::read(out.join(format!("L{level}.mzd"))).unwrap();
            (format!("{} {effort} {f}", c.name), dict)
        })
        .collect()
}

fn go_helper() -> Option<(PathBuf, PathBuf)> {
    let go = PathBuf::from(std::env::var_os("MINLZ_DICTGO")?);
    let dir = std::env::temp_dir().join(format!("minlz-dictbuild-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    Some((go, dir))
}

/// Rust builds what Go built for the vector file.
#[test]
fn vectors() {
    let want = String::from_utf8(repo_file(VECTORS)).unwrap();
    let cases = cases();
    let runs: Vec<(&Case, usize)> = cases
        .iter()
        .flat_map(|c| c.efforts.iter().map(move |&e| (c, e)))
        .collect();
    let next = AtomicUsize::new(0);
    // A few cases build at once, as the builds of small samples leave cores idle, and share the
    // cores, as each worker of a build holds its own tables. All cases at once, each on every core,
    // took about 4 GB in debug builds.
    const CASES: usize = 4;
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let checked: usize = std::thread::scope(|s| {
        let workers: Vec<_> = (0..CASES)
            .map(|_| {
                s.spawn(|| {
                    let mut n = 0;
                    while let Some(&(c, effort)) = runs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let builds = rust_builds(c, effort, cpus.div_ceil(CASES));
                        let levels: Vec<Level> = builds.iter().map(|b| b.level).collect();
                        assert_eq!(levels, c.levels, "{} {effort}", c.name);
                        for b in &builds {
                            let got = masked(&line(c.name, effort, b));
                            let key = format!("{} {effort} {} ", c.name, b.level as i32);
                            let w = want.lines().find(|l| l.starts_with(&key)).map(masked);
                            assert_eq!(Some(got), w, "{VECTORS}");
                        }
                        n += builds.len();
                    }
                    n
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).sum()
    });
    assert!(checked > 0);
}

/// Rust builds the dictionaries that Go builds, byte for byte.
#[test]
fn go_builds_same() {
    let Some((go, dir)) = go_helper() else {
        eprintln!("skip: set MINLZ_DICTGO to a build of _helpers/dictgo");
        return;
    };
    let mut fails = String::new();
    for c in cases() {
        for &effort in c.efforts {
            let rust = rust_builds(&c, effort, 0);
            let gos = go_builds(&go, &dir, &c, effort);
            assert_eq!(rust.len(), gos.len());
            for (b, (want, dict)) in rust.iter().zip(&gos) {
                let got = line(c.name, effort, b);
                if masked(&got) != masked(want) || b.dict.as_bytes() != &dict[..] {
                    writeln!(fails, "{got}\n    Go: {want}").unwrap();
                }
            }
        }
    }
    assert!(fails.is_empty(), "other builds than Go's:\n{fails}");
}

/// Writes the vector file with Go's builds of the cases.
#[test]
#[ignore = "needs MINLZ_DICTGO; rewrites tests/fixtures/dict_build.txt"]
fn write_vectors() {
    let (go, dir) = go_helper().expect("MINLZ_DICTGO");
    let mut out = String::from(
        "# Go's BuildDicts and BuildStreamDicts of the cases of tests/dict_build.rs,\n\
         # written by its write_vectors with _helpers/dictgo. Per build: the case, the effort, Go's level, the ID,\n\
         # the size of the dictionary, and the DictBuild fields from Without to TestBytes.\n",
    );
    for c in cases() {
        for &effort in c.efforts {
            for (l, _) in go_builds(&go, &dir, &c, effort) {
                out.push_str(&l);
                out.push('\n');
            }
        }
    }
    std::fs::write(Path::new(env!("CARGO_MANIFEST_DIR")).join(VECTORS), out).unwrap();
}
