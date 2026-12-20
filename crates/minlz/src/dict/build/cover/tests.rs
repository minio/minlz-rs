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
//
// zstd_shuffle is based on zstd v1.5.7 programs/dibio.c,
// Copyright (c) Meta Platforms, Inc. and affiliates, released under BSD License, see LICENSE-zstd.

//! Go's `internal/cover/cover_test.go`, and golden values from Go.

use super::*;
use crate::xxh3;
use Input::*;
use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

/// The xorshift64 of Go's `records`: steps the state and returns it modulo n.
struct Rnd(u64);

impl Rnd {
    fn rnd(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// Go's `records`: n JSON-like records of a few hundred bytes from a fixed generator.
fn records(n: usize) -> Vec<Vec<u8>> {
    let words: Vec<&str> = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu \
        xi omicron pi rho sigma tau upsilon phi chi psi omega"
        .split_whitespace()
        .collect();
    let word = |r: &mut Rnd| words[r.rnd(words.len())];
    let mut r = Rnd(1);
    (0..n)
        .map(|i| {
            let (login, num, kind, admin, followers) =
                (word(&mut r), r.rnd(1000), word(&mut r), r.rnd(2) == 0, r.rnd(100_000));
            let mut s = format!(
                r#"{{"id":{},"login":"{login}{num}","type":"{kind}","admin":{admin},"followers":{followers},"bio":""#,
                1000 + 7 * i
            );
            for _ in 0..r.rnd(60) {
                s += word(&mut r);
                s += " ";
            }
            s += r#""}"#;
            s.into_bytes()
        })
        .collect()
}

/// The inputs of the golden values.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Input {
    /// `records(800)`.
    Records,
    /// The lines of testdata/Mark.Twain-Tom.Sawyer.txt, some shorter than a d-mer.
    Lines,
    /// 400 samples of up to 1199 bytes of 4 letters, some empty.
    Noise,
    /// 300 samples of 1000 bytes, 99% 'a': long windows of one hash, whose window counts wrap.
    Runs,
}

fn samples(input: Input) -> Vec<Vec<u8>> {
    match input {
        Records => records(800),
        Lines => {
            let p = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../testdata/Mark.Twain-Tom.Sawyer.txt");
            std::fs::read(p)
                .unwrap()
                .split_inclusive(|&b| b == b'\n')
                .map(<[u8]>::to_vec)
                .collect()
        }
        Noise => {
            let mut r = Rnd(7);
            (0..400)
                .map(|_| {
                    let n = r.rnd(1200);
                    (0..n).map(|_| b'a' + r.rnd(4) as u8).collect()
                })
                .collect()
        }
        Runs => {
            let mut r = Rnd(9);
            (0..300)
                .map(|_| {
                    (0..1000)
                        .map(|_| {
                            if r.rnd(100) == 0 {
                                b'b' + r.rnd(4) as u8
                            } else {
                                b'a'
                            }
                        })
                        .collect()
                })
                .collect()
        }
    }
}

/// The samples as the functions take them: concatenated, and their lengths.
fn join<S: Borrow<[u8]>>(samples: &[S]) -> (Vec<u8>, Vec<usize>) {
    (
        samples.concat(),
        samples.iter().map(|s| s.borrow().len()).collect(),
    )
}

const fn p(k: usize, d: usize, f: u32, accel: usize, per_sample: bool) -> Params {
    Params {
        k,
        d,
        f,
        accel,
        per_sample,
    }
}

// The golden values come from a Go test, `_helpers/dictgo/gen/zz_rsgolden_test.go` run in
// internal/cover of Go 9a8a7ce, which makes the same inputs, runs Go's FastCover, Optimize (with
// `uncovered`) and Refill on them, and prints the length and XXH3-64 (zeebo/xxh3) of each content.

/// Samples, bytes and XXH3-64 of the joined samples of each input.
const INPUTS: [(Input, usize, usize, u64); 4] = [
    (Records, 800, 193119, 0x2cacbbb865bb7f5a),
    (Lines, 396, 14168, 0x3879d2f331de5f67),
    (Noise, 400, 237030, 0x28bece570f2e8150),
    (Runs, 300, 300000, 0x10c2ef6dd51d7051),
];

/// Input, params, size, and the length and XXH3-64 of the content. The first two are Go's
/// `recordCases` (the generator checks their CRC-32s), which Go's TestZstd checks against zstd.
#[rustfmt::skip]
const FAST_COVER: &[(Input, Params, usize, usize, u64)] = &[
    (Records, p(200, 8, 20, 1, false), 16384, 16384, 0xb60c95cb1d1f76ae),
    (Records, p(64, 6, 12, 3, false), 4096, 4096, 0x403a2195c9b2ea8e),
    (Records, p(1024, 8, 20, 1, true), 32768, 32768, 0xbb84024631db7401),
    (Records, p(50, 6, 16, 10, false), 1000, 1000, 0x91b2e0ae6c48fc1d),
    (Lines, p(200, 6, 20, 1, false), 4096, 4096, 0x551c43df2d85b04e),
    (Lines, p(1000, 8, 20, 1, false), 65536, 14165, 0xfaad19d653b467ff),
    (Lines, p(64, 8, 10, 2, true), 2048, 2045, 0xdafdbf76fbdd69bb),
    (Noise, p(300, 8, 14, 1, false), 8192, 8192, 0x432a95307a7e9202),
    (Noise, p(128, 6, 8, 5, true), 6000, 896, 0x459b259912dfd323),
    (Noise, p(2000, 6, 20, 1, false), 51200, 23073, 0x219b884a639c2668),
    (Runs, p(100000, 8, 1, 1, false), 120000, 68139, 0x7143f1c390573210),
    (Runs, p(70000, 6, 2, 1, true), 70000, 68670, 0x7d93956c01117729),
    (Runs, p(16, 8, 22, 1, false), 512, 512, 0x31eb531a7cbf0045),
];

/// `OptimizeParams::default()`, for the tables.
const OPT: OptimizeParams = OptimizeParams {
    k: None,
    d: None,
    steps: 40,
    f: 20,
    accel: 1,
    per_sample: false,
    levels: 1,
    workers: 1,
};

/// The length and XXH3-64 of a content, and the params that selected it.
type Chosen = (usize, u64, Params);

/// Input, size, parameters, and the choice of each level.
#[rustfmt::skip]
const OPTIMIZE: &[(Input, usize, OptimizeParams, &[Chosen])] = &[
    (Records, 8192, OptimizeParams { steps: 4, levels: 2, workers: 3, ..OPT },
        &[(8192, 0x696496086344381c, p(50, 8, 20, 1, false)), (8192, 0x677d8ad02931fc3a, p(1511, 8, 20, 1, false))]),
    (Records, 8192, OptimizeParams { steps: 4, per_sample: true, ..OPT },
        &[(8192, 0xfddf326f8050a0b7, p(50, 8, 20, 1, true))]),
    (Lines, 4096, OptimizeParams { steps: 8, f: 12, accel: 2, per_sample: true, levels: 2, workers: 2, ..OPT },
        &[(4096, 0x81b985263574fa67, p(1994, 6, 12, 2, true)), (4096, 0x300cc2eb8462a52e, p(1508, 8, 12, 2, true))]),
    (Noise, 8192, OptimizeParams { k: Some(300), steps: 4, workers: 4, ..OPT },
        &[(8192, 0x5b9d4d93c9f7755e, p(300, 6, 20, 1, false))]),
    (Noise, 2048, OptimizeParams { d: Some(6), steps: 3, levels: 2, ..OPT },
        &[(2048, 0x7038e1b4340f0fdf, p(50, 6, 20, 1, false)), (2048, 0xdd313951125f8e93, p(700, 6, 20, 1, false))]),
];

/// Keep or nothing, size, params, and the length and XXH3-64 of the content.
type Refilled = (bool, usize, Params, usize, u64);

/// Input, the params and size of a base content from the first 3/4 of the samples, keep =
/// `base[len * from / 6..len * to / 6]`, and the refills.
#[rustfmt::skip]
#[allow(clippy::type_complexity)]
const REFILL:&[(Input, Params, usize, usize, usize, &[Refilled])] = &[
    (Records, p(1024, 8, 20, 1, false), 8192, 3, 6, &[
        (true, 4096, p(1024, 8, 20, 1, false), 4096, 0x485fe71ccdc3f15d),
        (true, 4096, p(1024, 6, 20, 1, false), 4096, 0xab2e0c664b806ddb),
        (false, 8192, p(1024, 8, 20, 1, false), 8192, 0x1c4439207ff67401),
    ]),
    (Noise, p(300, 6, 14, 1, true), 6000, 0, 2, &[
        (true, 3000, p(300, 6, 14, 1, true), 3000, 0xe40e02f65bcde2ff),
        (true, 5000, p(9000, 8, 14, 1, true), 5000, 0x7874507d82e8caec),
        (true, 7, p(300, 6, 14, 1, true), 7, 0xa26a844213f12891),
    ]),
];

#[test]
fn golden_inputs() {
    for (input, n, bytes, hash) in INPUTS {
        let s = samples(input);
        let (data, _) = join(&s);
        assert_eq!(
            (s.len(), data.len(), xxh3::hash(&data)),
            (n, bytes, hash),
            "{input:?}"
        );
    }
}

#[test]
fn golden_fast_cover() {
    for &(input, p, size, len, hash) in FAST_COVER {
        let (data, lens) = join(&samples(input));
        let got = fast_cover(&data, &lens, size, &p).unwrap();
        assert_eq!(
            (got.len(), xxh3::hash(&got)),
            (len, hash),
            "{input:?} {p:?} size {size}"
        );
    }
}

#[test]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn golden_optimize() {
    for &(input, size, o, want) in OPTIMIZE {
        let (data, lens) = join(&samples(input));
        for workers in [o.workers, 1, 5] {
            let got = optimize(
                &data,
                &lens,
                size,
                &OptimizeParams { workers, ..o },
                uncovered,
            )
            .unwrap();
            let got: Vec<_> = got
                .iter()
                .map(|(c, p)| (c.len(), xxh3::hash(c), *p))
                .collect();
            assert_eq!(
                got, want,
                "{input:?} size {size} {o:?} with {workers} workers"
            );
        }
    }
}

#[test]
fn golden_refill() {
    for &(input, base_p, size, from, to, wants) in REFILL {
        let s = samples(input);
        let (data, lens) = join(&s[..s.len() * 3 / 4]);
        let base = fast_cover(&data, &lens, size, &base_p).unwrap();
        let keep = &base[base.len() * from / 6..base.len() * to / 6];
        let args: Vec<(&[u8], usize, Params)> = wants
            .iter()
            .map(|&(k, size, p, ..)| (if k { keep } else { &[] }, size, p))
            .collect();
        let got: Vec<_> = refill(&data, &lens, &args)
            .unwrap()
            .iter()
            .map(|r| (r.len(), xxh3::hash(r)))
            .collect();
        let want: Vec<_> = wants.iter().map(|w| (w.3, w.4)).collect();
        assert_eq!(got, want, "{input:?}");
    }
}

#[test]
fn fast_cover_errors() {
    let (data, lens) = join(&records(800));
    for p in [
        p(100, 7, 20, 1, false),
        p(5, 6, 20, 1, false),
        p(1 << 20, 8, 20, 1, false),
        p(100, 8, 32, 1, false),
        p(100, 8, 20, 11, false),
        p(100, 8, 0, 1, false),
        p(100, 8, 20, 0, false),
    ] {
        assert_eq!(
            fast_cover(&data, &lens, 1 << 10, &p),
            Err(Error::Params),
            "{p:?}"
        );
    }
    assert_eq!(
        fast_cover(b"1234567", &[7], 1 << 10, &Params::new(100, 8)),
        Err(Error::Samples)
    );
}

/// Go's `uncovered`: scores content by the test bytes that 8-byte matches into it can't cover.
/// Level 1 scores the opposite, so it chooses the worst candidate.
fn uncovered(content: &[u8], test: &[&[u8]], level: usize) -> i64 {
    let grams: HashSet<&[u8]> = content.windows(8).collect();
    let mut n = 0;
    for s in test {
        let mut i = 0;
        while i < s.len() {
            if i + 8 <= s.len() && grams.contains(&s[i..i + 8]) {
                i += 8;
            } else {
                n += 1;
                i += 1;
            }
        }
    }
    if level == 1 { -n } else { n }
}

#[test]
#[cfg_attr(target_arch = "wasm32", ignore = "wasm32-wasip1 has no threads")]
fn optimize_candidates() {
    const SIZE: usize = 8 << 10;
    let s = records(800);
    let (data, lens) = join(&s);
    let (train, train_lens) = join(&s[..600]);
    let test: Vec<&[u8]> = s[600..].iter().map(Vec::as_slice).collect();
    let scored = Mutex::new(HashMap::new());
    let score = |c: &[u8], test: &[&[u8]], level: usize| {
        let s = uncovered(c, test, level);
        if level == 0 {
            scored.lock().unwrap().insert(c.to_vec(), s);
        }
        s
    };
    let o = OptimizeParams {
        steps: 4,
        levels: 2,
        workers: 3,
        ..OPT
    };
    let got = optimize(&data, &lens, SIZE, &o, score).unwrap();
    let scored = scored.into_inner().unwrap();
    // zstd's candidates for steps = 4, in its order. Level 1 chooses the worst.
    let (mut best, mut worst) = (None::<(i64, Params)>, None::<(i64, Params)>);
    for d in [6, 8] {
        for k in [50, 537, 1024, 1511, 1998] {
            let p = Params::new(k, d);
            let c = fast_cover(&train, &train_lens, SIZE, &p).unwrap();
            let s = *scored
                .get(&c)
                .unwrap_or_else(|| panic!("k={k} d={d} not scored"));
            assert_eq!(
                s,
                uncovered(&c, &test, 0),
                "k={k} d={d} scored on other samples"
            );
            if best.is_none_or(|b| s < b.0) {
                best = Some((s, p));
            }
            if worst.is_none_or(|w| s > w.0) {
                worst = Some((s, p));
            }
        }
    }
    assert_eq!(scored.len(), 10, "candidates scored");
    let want = [best.unwrap().1, worst.unwrap().1];
    assert_ne!(want[0], want[1]);
    assert_eq!(got.iter().map(|g| g.1).collect::<Vec<_>>(), want);
    for (c, p) in &got {
        assert!(
            *c == fast_cover(&train, &train_lens, SIZE, p).unwrap(),
            "{p:?}: content differs from fast_cover"
        );
    }
    let one = optimize(
        &data,
        &lens,
        SIZE,
        &OptimizeParams { steps: 4, ..OPT },
        uncovered,
    )
    .unwrap();
    assert!(
        one == got[..1],
        "one worker and level: {:?}, want {:?} and the same content",
        one[0].1,
        got[0].1
    );
    assert_eq!(
        optimize(&data, &lens, 40, &OPT, uncovered),
        Err(Error::Params),
        "no candidate fits size 40"
    );
}

#[test]
fn per_sample() {
    const SIZE: usize = 8 << 10;
    let s: [&[u8]; 3] = [
        &b"abcdefgh".repeat(10),
        b"12345678abcdefgh",
        b"xx12345678yy",
    ];
    let (data, lens) = join(&s);
    for (per_sample, ab, nums) in [(false, 11, 2), (true, 2, 2)] {
        let t = Trainer::new(
            &data,
            &lens,
            &Params {
                per_sample,
                ..Params::new(8, 8)
            },
        );
        let got = (t.freqs[t.hash(b"abcdefgh")], t.freqs[t.hash(b"12345678")]);
        assert_eq!(got, (ab, nums), "per_sample {per_sample}");
    }
    let s = records(800);
    let (data, lens) = join(&s);
    let (train, train_lens) = join(&s[..600]);
    let o = OptimizeParams {
        steps: 4,
        per_sample: true,
        ..OPT
    };
    let (c, p) = &optimize(&data, &lens, SIZE, &o, uncovered).unwrap()[0];
    assert!(p.per_sample);
    assert!(
        *c == fast_cover(&train, &train_lens, SIZE, p).unwrap(),
        "{p:?}: content differs from fast_cover"
    );
    let q = Params {
        per_sample: false,
        ..*p
    };
    assert!(
        *c != fast_cover(&train, &train_lens, SIZE, &q).unwrap(),
        "counting per sample selects the same content"
    );
}

/// segment picks the window whose counts add up to the most, also where the sum takes more than 32
/// bits, as in samples of 4 GiB or more.
#[test]
fn segment_large_counts() {
    let data = &b"abcdefghijklmnopqrstuvwxyz"[..];
    let mut t = Trainer {
        data,
        dmers: data.len() - 7,
        d: 8,
        f: 20,
        freqs: vec![0; 1 << 20],
    };
    // Windows of 2 d-mers: those at 0 and 1 count 2^32 together, more than the one at 10.
    for (at, n) in [(0, 1 << 31), (1, 1 << 31), (10, (1 << 31) + 5)] {
        let h = t.hash(&data[at..]);
        t.freqs[h] = n;
    }
    let mut freqs = std::mem::take(&mut t.freqs);
    let mut seg = vec![0; freqs.len()];
    assert_eq!(
        t.segment(&mut freqs, &mut seg, 0, t.dmers, 9),
        (0, 2, 1 << 32)
    );
}

/// refill selects fewer strings of the content it is given to keep than fast_cover does, for both
/// sizes of d-mers at once, and with nothing to keep selects as fast_cover.
#[test]
fn refill_keeps() {
    const SIZE: usize = 8 << 10;
    let s = records(800);
    let (data, lens) = join(&s);
    let (train, train_lens) = join(&s[..600]);
    for per_sample in [false, true] {
        let o = OptimizeParams {
            steps: 4,
            per_sample,
            ..OPT
        };
        let (want, wp) = &optimize(&data, &lens, SIZE, &o, uncovered).unwrap()[0];
        let other = Params {
            d: 14 - wp.d,
            ..*wp
        };
        let keep = &want[want.len() / 2..];
        let rs = refill(
            &train,
            &train_lens,
            &[
                (keep, SIZE / 2, *wp),
                (keep, SIZE / 2, other),
                (&[], SIZE, *wp),
            ],
        )
        .unwrap();
        let kept: HashSet<&[u8]> = keep.windows(8).collect();
        // Segments can hold d-mers without counts, and these records share most strings, so compare
        // with fast_cover.
        let in_keep = |c: &[u8]| c.windows(8).filter(|w| kept.contains(w)).count();
        for (r, p) in rs.iter().zip([wp, &other]) {
            let c = fast_cover(&train, &train_lens, SIZE / 2, p).unwrap();
            assert!(
                !r.is_empty() && r.len() <= SIZE / 2 && in_keep(r) < in_keep(&c),
                "per_sample {per_sample}, {p:?}: refill of {} bytes has {} strings of the content kept, fast_cover {}",
                r.len(),
                in_keep(r),
                in_keep(&c)
            );
        }
        assert!(
            rs[2] == *want,
            "per_sample {per_sample}: refill of no content differs from fast_cover"
        );
    }
}

/// DiB_shuffle of zstd v1.5.7 programs/dibio.c, which orders the sample files.
fn zstd_shuffle(s: &mut [usize]) {
    let mut seed = 0xFD2F_B528u32;
    for i in (1..s.len()).rev() {
        seed = (seed.wrapping_mul(2_654_435_761) ^ 2_246_822_519).rotate_left(13);
        s.swap(i, (seed >> 5) as usize % (i + 1));
    }
}

/// A scratch directory for zstd, removed with the files it names on drop.
struct Scratch {
    dir: PathBuf,
    files: Vec<PathBuf>,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("minlz-cover-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch {
            dir,
            files: Vec::new(),
        }
    }

    fn file(&mut self, name: &str) -> PathBuf {
        let f = self.dir.join(name);
        self.files.push(f.clone());
        f
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for f in &self.files {
            let _ = std::fs::remove_file(f);
        }
        let _ = std::fs::remove_dir(&self.dir);
    }
}

/// Writes each sample to a file and returns a --filelist for them, ordered so that zstd's shuffle
/// loads them in the order of samples.
fn zstd_list(dir: &mut Scratch, samples: &[Vec<u8>]) -> PathBuf {
    let mut perm: Vec<usize> = (0..samples.len()).collect();
    zstd_shuffle(&mut perm);
    let mut names = vec![String::new(); samples.len()];
    for (i, s) in samples.iter().enumerate() {
        assert!(
            !s.is_empty() && s.len() <= 128 << 10,
            "sample {i} has {} bytes; zstd skips empty ones and cuts at 128 KiB",
            s.len()
        );
        let f = dir.file(&i.to_string());
        std::fs::write(&f, s).unwrap();
        names[perm[i]] = f.to_str().unwrap().to_owned();
    }
    let list = dir.file("list");
    std::fs::write(&list, names.join("\n")).unwrap();
    list
}

/// Runs zstd --train-fastcover=args and returns the dictionary and zstd's output.
fn zstd_train(
    bin: &OsStr,
    dir: &mut Scratch,
    list: &Path,
    size: usize,
    args: &str,
) -> (Vec<u8>, String) {
    let out = dir.file(&format!("dict{}", dir.files.len()));
    let mut filelist = OsString::from("--filelist=");
    filelist.push(list);
    let o = Command::new(bin)
        .arg(format!("--train-fastcover={args}"))
        .arg(format!("--maxdict={size}"))
        .arg("-T1")
        .arg(filelist)
        .arg("-o")
        .arg(&out)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(
        o.status.success(),
        "zstd --train-fastcover={args}: {}\n{stderr}",
        o.status
    );
    (std::fs::read(&out).unwrap(), stderr)
}

/// Checks that zstd's dictionary holds our content, less the end that ZDICT_finalizeDictionary drops
/// to fit its header into a full dictionary.
fn same_content(name: &str, mine: &[u8], dict: &[u8], size: usize) {
    // Without a zstd decoder at hand, the content starts after the repeat offsets 1, 4 and 8 that
    // ZDICT_finalizeDictionary writes after the entropy tables. Entropy tables that hold these 12
    // bytes would fail the test, not pass it.
    const REPS: [u8; 12] = [1, 0, 0, 0, 4, 0, 0, 0, 8, 0, 0, 0];
    assert_eq!(
        dict[..4],
        0xEC30_A437u32.to_le_bytes(),
        "{name}: not a zstd dictionary"
    );
    let reps = dict[8..].windows(12).position(|w| w == REPS);
    let zc = &dict[8 + 12 + reps.unwrap_or_else(|| panic!("{name}: no repeat offsets"))..];
    let i = zc.iter().zip(mine).take_while(|(a, b)| a == b).count();
    assert_eq!(
        i,
        zc.len(),
        "{name}: zstd's {} bytes differ from our {} at {i}",
        zc.len(),
        mine.len()
    );
    assert!(
        zc.len() == mine.len() || dict.len() >= size,
        "{name}: zstd has our first {} of {} bytes in a dictionary of {} < {size}",
        zc.len(),
        mine.len(),
        dict.len()
    );
    eprintln!(
        "{name}: zstd has our {} bytes less the last {}",
        mine.len(),
        mine.len() - zc.len()
    );
}

/// The regular files in a tar, cut to their first 128 KiB as zstd cuts them, or the first 4 MiB of
/// any other file in 4 KiB pieces.
fn load_samples(path: &Path) -> std::io::Result<Vec<Vec<u8>>> {
    let mut f = std::fs::File::open(path)?;
    let mut b = Vec::new();
    if !path.extension().is_some_and(|e| e == "tar") {
        f.by_ref().take(4 << 20).read_to_end(&mut b)?;
        return Ok(b.chunks(4 << 10).map(<[u8]>::to_vec).collect());
    }
    f.read_to_end(&mut b)?;
    // Each entry is a 512-byte header, with the octal size at 124 and the type at 156, and its data
    // in 512-byte blocks. Two zero blocks end the tar.
    let mut out = Vec::new();
    let mut h = &b[..];
    while h.len() >= 512 && h[..512].iter().any(|&c| c != 0) {
        let size = std::str::from_utf8(&h[124..136])
            .ok()
            .and_then(|s| usize::from_str_radix(s.trim_matches(['\0', ' ']), 8).ok())
            .expect("tar entry size");
        if matches!(h[156], b'0' | 0) && size > 0 {
            out.push(h[512..512 + size.min(128 << 10)].to_vec());
        }
        h = &h[(512 + size.next_multiple_of(512)).min(h.len())..];
    }
    Ok(out)
}

/// Go's TestZstd: compares the content with zstd v1.5.x's --train-fastcover on the inputs without
/// empty samples and the files listed in COVERDATA (separated as in PATH). Go compares only
/// `records(800)` at its two `recordCases`; this also takes the other cases of [`FAST_COVER`]
/// that zstd can make. COVERZSTD names the zstd binary; the test passes without it, so CI doesn't
/// depend on the installed zstd.
#[test]
fn zstd() {
    let Some(bin) = std::env::var_os("COVERZSTD") else {
        eprintln!("COVERZSTD not set");
        return;
    };
    let v = Command::new(&bin).arg("-V").output().expect("COVERZSTD");
    let v = String::from_utf8_lossy(&v.stdout);
    if !v.contains(" v1.5.") {
        eprintln!("want zstd v1.5.x, have {v:?}");
        return;
    }
    let mut sets: Vec<_> = [(Records, 8 << 10), (Lines, 4 << 10), (Runs, 8 << 10)]
        .into_iter()
        .map(|(input, opt)| {
            let cases = FAST_COVER
                .iter()
                .filter(|c| c.0 == input && !c.1.per_sample)
                .map(|c| (c.1, c.2));
            (
                format!("{input:?}"),
                samples(input),
                cases.collect::<Vec<_>>(),
                opt,
            )
        })
        .collect();
    let files = std::env::var_os("COVERDATA").unwrap_or_default();
    for path in std::env::split_paths(&files).filter(|p| !p.as_os_str().is_empty()) {
        let samples = match load_samples(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("skipped {}: {e}", path.display());
                continue;
            }
            r => r.unwrap(),
        };
        let cases = vec![
            (Params::new(1024, 8), 110 << 10),
            (
                Params {
                    f: 16,
                    ..Params::new(200, 6)
                },
                128 << 10,
            ),
            (
                Params {
                    accel: 4,
                    ..Params::new(50, 8)
                },
                64 << 10,
            ),
            (
                Params {
                    f: 22,
                    accel: 2,
                    ..Params::new(1998, 6)
                },
                16 << 10,
            ),
        ];
        sets.push((
            path.file_name().unwrap().to_string_lossy().into_owned(),
            samples,
            cases,
            110 << 10,
        ));
    }
    for (name, samples, cases, opt) in sets {
        let mut dir = Scratch::new(&name);
        let list = zstd_list(&mut dir, &samples);
        let (data, lens) = join(&samples);
        for (p, size) in cases {
            let args = format!("k={},d={},f={},accel={}", p.k, p.d, p.f, p.accel);
            let (dict, _) = zstd_train(&bin, &mut dir, &list, size, &args);
            let mine = fast_cover(&data, &lens, size, &p).unwrap();
            same_content(&format!("{name} {p:?} size {size}"), &mine, &dict, size);
        }
        // zstd's optimizer reports its choice, which must give its content from the first 75%.
        let (dict, out) = zstd_train(&bin, &mut dir, &list, opt, "steps=4");
        let mut p = Params::new(0, 0);
        for l in out.split(['\n', '\r']) {
            if let Some(v) = l.strip_prefix("k=") {
                p.k = v.parse().unwrap_or(0);
            }
            if let Some(v) = l.strip_prefix("d=") {
                p.d = v.parse().unwrap_or(0);
            }
        }
        assert!(
            [50, 537, 1024, 1511, 1998].contains(&p.k) && matches!(p.d, 6 | 8),
            "zstd chose {p:?}:\n{out}"
        );
        let (train, train_lens) = join(&samples[..samples.len() * 3 / 4]);
        let mine = fast_cover(&train, &train_lens, opt, &p).unwrap();
        same_content(
            &format!("{name} optimizer's {p:?} size {opt}"),
            &mine,
            &dict,
            opt,
        );
    }
}
