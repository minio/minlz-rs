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

//! `mz` with dictionaries: `--dict`, `--dict.id`, `--dict.dir` and `<id>.mzd` files found as Go's
//! mz finds them (Go `TestDictStreams`).

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use minlz::Dict;
use minlz::stream::{Reader, WriterBuilder};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_dir() -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "mz_dict_test_{}_{}",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&p).unwrap();
    p
}

/// Lines of text: a hex number, then the same words. A dictionary of other lines helps.
fn payload(seed: u64, size: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(size);
    let mut x = seed;
    while v.len() < size {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(0x1234);
        let words = ["the quick brown fox", "jumps over", "the lazy dog"][x as usize % 3];
        v.extend_from_slice(format!("line {x:016x}: {words} {}\n", x >> 50).as_bytes());
    }
    v.truncate(size);
    v
}

/// The dictionary of the tests, also written to `dir/d.mzd`.
fn test_dict(dir: &Path) -> Dict {
    let d = Dict::from_content(&payload(1000, 32 << 10), None).unwrap();
    fs::write(dir.join("d.mzd"), d.as_bytes()).unwrap();
    d
}

fn id_string(d: &Dict) -> String {
    let id = d.id();
    format!(
        "{:04x}-{:04x}-{:04x}-{:04x}",
        id >> 48,
        id >> 32 & 0xffff,
        id >> 16 & 0xffff,
        id & 0xffff
    )
}

/// The file that mz finds `d` by.
fn dict_file(d: &Dict) -> String {
    id_string(d) + ".mzd"
}

/// `bin` run in `dir`, without dictionaries from the environment.
fn cmd(bin: &Path, dir: &Path, args: &[&str]) -> Command {
    let mut c = Command::new(bin);
    c.args(args).current_dir(dir).env_remove("MZ_DICT_PATH");
    c
}

fn mz(dir: &Path, args: &[&str]) -> Command {
    cmd(Path::new(env!("CARGO_BIN_EXE_mz")), dir, args)
}

/// Runs `c`, which must succeed, and returns its stdout.
fn ok(c: &mut Command) -> Vec<u8> {
    let out = c.output().unwrap();
    assert!(
        out.status.success(),
        "{c:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

/// Runs `c`, which must fail with `want` in its error.
fn fail(c: &mut Command, want: &str) {
    let out = c.output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{c:?} succeeded");
    assert!(stderr.contains(want), "{c:?}: want {want:?} in: {stderr}");
}

/// Compresses `data` with the library: blocks of 64 KiB, an index, and `d` by ID or embedded.
fn stream(data: &[u8], d: &Dict, by_id: bool) -> Vec<u8> {
    let b = WriterBuilder::new().block_size(64 << 10).append_index();
    let b = if by_id {
        b.dict_by_id(d.clone())
    } else {
        b.dict(d.clone())
    };
    let mut w = b.build(Vec::new()).unwrap();
    w.write_all(data).unwrap();
    w.finish().unwrap()
}

/// Reports whether `stream` decodes to `data` without dictionaries, or else stops at a missing
/// `d`.
fn decodes_alone(stream: &[u8], data: &[u8], d: &Dict) -> bool {
    let mut got = Vec::new();
    match Reader::new(stream).read_to_end(&mut got) {
        Ok(_) => {
            assert!(got == data);
            true
        }
        Err(e) => {
            assert_eq!(e.kind(), io::ErrorKind::NotFound, "{e}");
            assert!(matches!(
                e.get_ref().and_then(|i| i.downcast_ref()),
                Some(&minlz::stream::Error::DictMissing(id)) if id == d.id()
            ));
            false
        }
    }
}

const LEVELS: &[&[&str]] = &[
    &[],
    &["-0"],
    &["-xfast"],
    &["-1"],
    &["-3"],
    &["--ultra"],
    &["--classic"],
    &["--classic", "-1"],
    &["--classic", "--ultra"],
    &["--simd.delta"],
];

/// Streams embed the dictionary, or with `--dict.id` only name it, at every level, with the
/// single-threaded and the concurrent writer and reader.
#[test]
fn dict_streams() {
    let dir = tmp_dir();
    let d = test_dict(&dir);
    let data = payload(7, 200 << 10);
    fs::write(dir.join("x"), &data).unwrap();
    for &level in LEVELS {
        for by_id in [false, true] {
            for (c_cpu, d_cpu) in [("1", "4"), ("4", "1")] {
                let mut args = vec!["c", "-q", "--verify", "--dict", "d.mzd", "--cpu", c_cpu];
                args.extend(["--block-size", "64K", "-o", "x.mz"]);
                args.extend(level);
                if by_id {
                    args.push("--dict.id");
                }
                ok(mz(&dir, &args).arg("x"));
                let s = fs::read(dir.join("x.mz")).unwrap();
                assert_eq!(decodes_alone(&s, &data, &d), !by_id, "{args:?}");
                let args = ["d", "-q", "-c", "--dict", "d.mzd", "--cpu", d_cpu, "x.mz"];
                assert!(ok(&mut mz(&dir, &args)) == data, "{args:?}");
                let args = ["verify", "-q", "--dict", "d.mzd", "x.mz"];
                ok(&mut mz(&dir, &args));
            }
        }
    }
    // The dictionary makes data like its content smaller. Streams only name it here, as it is
    // larger than the data.
    fs::write(dir.join("p"), &payload(1000, 32 << 10)[..16 << 10]).unwrap();
    for block in [&[][..], &["--block"]] {
        let size = |args: &[&str]| {
            let args = [&["c", "-q", "-c", "--classic"], block, args, &["p"]].concat();
            ok(&mut mz(&dir, &args)).len()
        };
        let (with, without) = (size(&["--dict", "d.mzd", "--dict.id"]), size(&[]));
        assert!(
            with * 4 < without,
            "{block:?}: {with} with, {without} without"
        );
    }
}

/// A stream that only names its dictionary needs it, also to seek, and finds it as `<id>.mzd`
/// next to the input, in the current directory, in `--dict.dir` or in `MZ_DICT_PATH`, in this
/// order, after the `--dict` files.
#[test]
fn dict_missing_and_found() {
    let dir = tmp_dir();
    let d = test_dict(&dir);
    let other = Dict::from_content(&payload(2000, 4 << 10), None).unwrap();
    let data = payload(8, 300 << 10);
    let n = data.len();
    fs::create_dir_all(dir.join("in")).unwrap();
    fs::write(dir.join("in/s.mz"), stream(&data, &d, true)).unwrap();
    let file = dict_file(&d);
    let missing = format!("dictionary {} missing", id_string(&d));
    let places = ["in", ".", "dicts", "p2"];
    for p in places {
        fs::create_dir_all(dir.join(p)).unwrap();
    }
    for args in [
        &["d", "-o", "y", "in/s.mz"][..],
        &["d", "--cpu", "4", "-o", "y", "in/s.mz"],
        &["d", "--offset", "50000", "-c", "in/s.mz"],
        &["tail", "in/s.mz"],
        &["verify", "in/s.mz"],
    ] {
        fail(&mut mz(&dir, args), &missing);
    }
    fail(
        &mut mz(&dir, &["d", "-c", "in/s.mz"]),
        &format!("give it with --dict, or as {file} next to the input"),
    );
    let sep = std::path::MAIN_SEPARATOR;
    fail(
        mz(&dir, &["cat", "--dict.dir", "dicts", "in/s.mz"]).env(
            "MZ_DICT_PATH",
            std::env::join_paths(["p1", "", "dicts"]).unwrap(),
        ),
        "(looked in in, ., dicts, p1)",
    );
    let stdin = fs::File::open(dir.join("in/s.mz")).unwrap();
    fail(
        mz(&dir, &["cat", "-"]).stdin(stdin),
        "in --dict.dir or in MZ_DICT_PATH (looked in .)",
    );
    assert!(ok(&mut mz(&dir, &["cat", "--dict", "d.mzd", "in/s.mz"])) == data);
    let args = ["tail", "--dict", "d.mzd", "--tail", "1000", "in/s.mz"];
    assert!(ok(&mut mz(&dir, &args)) == data[n - 1000..]);
    fail(
        &mut mz(&dir, &["d", "--dict.dir", "nodir", "-o", "y", "in/s.mz"]),
        "is not a directory",
    );
    fail(
        &mut mz(&dir, &["d", "--dict", "nofile.mzd", "-o", "y", "in/s.mz"]),
        "dictionary nofile.mzd: ",
    );
    fail(
        &mut mz(&dir, &["d", "--dict", "in/s.mz", "-o", "y", "in/s.mz"]),
        "dictionary in/s.mz: minlz: ",
    );

    // The places after the one that has it hold another dictionary under its name.
    let path = std::env::join_paths([dir.join("p1"), dir.join("p2")]).unwrap();
    for (i, at) in places.iter().enumerate() {
        let mut files = vec![(dir.join(at).join(&file), d.as_bytes())];
        files.extend(
            places[i + 1..]
                .iter()
                .map(|p| (dir.join(p).join(&file), other.as_bytes())),
        );
        for (f, b) in &files {
            fs::write(f, b).unwrap();
        }
        for (args, want) in [
            (&["d", "-c", "--cpu", "1"][..], &data[..]),
            (&["d", "-c", "--cpu", "4"], &data[..]),
            (&["cat", "--offset", "50000"], &data[50000..]),
            (&["tail", "--tail", "70000"], &data[n - 70000..]),
            (&["verify"], b""),
        ] {
            let args = [args, &["--dict.dir", "dicts", "in/s.mz"]].concat();
            let got = ok(mz(&dir, &args).env("MZ_DICT_PATH", &path));
            assert!(got == want, "at {at}: {args:?}");
        }
        for (f, _) in &files {
            fs::remove_file(f).unwrap();
        }
    }
    // Only regular files are dictionaries: another file by the name, such as a directory, or a
    // FIFO, whose opening would block, is skipped.
    fs::create_dir(dir.join("in").join(&file)).unwrap();
    fs::write(dir.join("dicts").join(&file), d.as_bytes()).unwrap();
    let got = ok(&mut mz(&dir, &["cat", "--dict.dir", "dicts", "in/s.mz"]));
    assert!(got == data, "skipping a directory");
    fs::remove_dir(dir.join("in").join(&file)).unwrap();
    fs::remove_file(dir.join("dicts").join(&file)).unwrap();

    // An absolute input path, and a relative one in the current directory.
    fs::write(dir.join("in").join(&file), d.as_bytes()).unwrap();
    let abs = dir.join("in/s.mz");
    let got = ok(Command::new(env!("CARGO_BIN_EXE_mz"))
        .args(["cat"])
        .arg(&abs)
        .env_remove("MZ_DICT_PATH"));
    assert!(got == data);
    assert!(ok(&mut mz(&dir.join("in"), &["cat", "s.mz"])) == data);

    // --dict comes first: another dictionary under the name is an error only without it.
    fs::write(dir.join("in").join(&file), other.as_bytes()).unwrap();
    fail(
        &mut mz(&dir, &["d", "-o", "y", "in/s.mz"]),
        &format!("in{sep}{file} has the ID {}", id_string(&other)),
    );
    ok(&mut mz(
        &dir,
        &["d", "-q", "--dict", "d.mzd", "-o", "y", "in/s.mz"],
    ));
    assert!(fs::read(dir.join("y")).unwrap() == data);
    fs::write(dir.join("o.mzd"), other.as_bytes()).unwrap();
    for list in [
        &["--dict", "o.mzd,d.mzd"][..],
        &["--dict", "o.mzd", "--dict", "d.mzd"],
    ] {
        let args = [&["cat"], list, &["in/s.mz"]].concat();
        assert!(ok(&mut mz(&dir, &args)) == data, "{args:?}");
    }
}

/// Seeks with an index into streams that embed or name their dictionary, alone and
/// concatenated: decoding starts after the dictionary chunk of the stream it lands in.
#[test]
fn dict_seek() {
    let dir = tmp_dir();
    let d = test_dict(&dir);
    let data = payload(9, 250 << 10);
    let n = data.len();
    let nl = |i: usize| i + data[i..].iter().position(|&b| b == b'\n').unwrap() + 1;
    for by_id in [false, true] {
        fs::write(dir.join("s.mz"), stream(&data, &d, by_id)).unwrap();
        for (args, want) in [
            (&["d", "-c", "--offset=100000"][..], &data[100000..]),
            (&["d", "-c", "--offset=100000+nl"], &data[nl(100000)..]),
            (
                &["d", "-c", "--offset=1000", "--tail=500"],
                &data[1000..1500],
            ),
            (&["tail"], &data[nl(n - 1024)..]),
            (&["tail", "--tail=200000"], &data[n - 200000..]),
        ] {
            let args = [args, &["--dict", "d.mzd", "s.mz"]].concat();
            assert!(ok(&mut mz(&dir, &args)) == want, "by ID {by_id}: {args:?}");
        }
    }
    // A stream that embeds the dictionary, then one that names it.
    let cat = [stream(&data, &d, false), stream(&data, &d, true)].concat();
    fs::write(dir.join("cat.mz"), &cat).unwrap();
    let all = [&data[..], &data].concat();
    for (args, want) in [
        (&["cat", "--cpu", "1"][..], &all[..]),
        (&["cat", "--cpu", "4"], &all[..]),
        (&["cat", "--offset", "5000"], &all[5000..]),
        (&["cat", "--offset", "300000"], &all[300000..]),
        (&["tail", "--tail", "1000"], &all[2 * n - 1000..]),
    ] {
        let args = [args, &["--dict", "d.mzd", "cat.mz"]].concat();
        assert!(ok(&mut mz(&dir, &args)) == want, "{args:?}");
    }
    let missing = format!("dictionary {} missing", id_string(&d));
    fail(&mut mz(&dir, &["cat", "cat.mz"]), &missing);
    fail(
        &mut mz(&dir, &["cat", "--offset", "300000", "cat.mz"]),
        &missing,
    );
}

/// Blocks are encoded with the dictionary, and need it given, as they don't name it.
#[test]
fn dict_blocks() {
    let dir = tmp_dir();
    let d = test_dict(&dir);
    let data = payload(10, 300 << 10);
    let n = data.len();
    fs::write(dir.join("x"), &data).unwrap();
    // The dictionary of a stream is not used for blocks.
    fs::write(dir.join(dict_file(&d)), d.as_bytes()).unwrap();
    for level in [&[][..], &["-1"], &["--classic"], &["--classic", "-3"]] {
        let args = [
            &["c", "-q", "--block", "--verify", "--dict", "d.mzd"],
            level,
        ]
        .concat();
        ok(mz(&dir, &args).args(["-o", "x.mzb", "x"]));
        let block = fs::read(dir.join("x.mzb")).unwrap();
        let mut got = Vec::new();
        d.decode(&mut got, &block).unwrap();
        assert!(got == data, "{level:?}");
        // Without a dictionary the block decodes only if it uses none.
        let alone = minlz::decode(&mut got, &block);
        assert!(
            alone.is_ok() || alone == Err(minlz::Error::DictMissing),
            "{level:?}"
        );
        for (args, want) in [
            (&["d", "-c"][..], &data[..]),
            (&["d", "-c", "--offset=1000"], &data[1000..]),
            (&["tail", "--tail=1000"], &data[n - 1000..]),
        ] {
            let args = [args, &["--dict", "d.mzd", "x.mzb"]].concat();
            assert!(ok(&mut mz(&dir, &args)) == want, "{level:?} {args:?}");
        }
        ok(&mut mz(&dir, &["verify", "-q", "--dict", "d.mzd", "x.mzb"]));
        if alone.is_ok() {
            continue;
        }
        for args in [&["d", "-c", "x.mzb"][..], &["verify", "x.mzb"]] {
            fail(
                &mut mz(&dir, args),
                "dictionary missing: give the dictionary of the block with --dict",
            );
        }
        for list in [
            &["--dict", "d.mzd,d.mzd"][..],
            &["--dict", "d.mzd", "--dict", "d.mzd"],
        ] {
            let args = [&["d", "-c"], list, &["x.mzb"]].concat();
            fail(&mut mz(&dir, &args), "give one --dict file");
        }
    }

    // Blocks hold the content and the block, but stored blocks don't use the dictionary.
    let big = vec![b'b'; 8 << 20];
    fs::write(dir.join("big"), &big).unwrap();
    fs::write(dir.join("big.mzb"), "old").unwrap();
    let args = ["c", "--block", "--dict", "d.mzd", "-o", "big.mzb", "big"];
    fail(
        &mut mz(&dir, &args),
        "maximum block size of 8 MiB minus the 32768 bytes of dictionary content exceeded",
    );
    assert_eq!(fs::read(dir.join("big.mzb")).unwrap(), b"old");
    let args = [
        "c", "-q", "--block", "-0", "--verify", "--dict", "d.mzd", "-o", "big.mzb", "big",
    ];
    ok(&mut mz(&dir, &args));
    assert!(ok(&mut mz(&dir, &["d", "-c", "--dict", "d.mzd", "big.mzb"])) == big);
}

/// Refusals before any output is written: a block size without room after the content, an output
/// over a `--dict` file, `--rm` of the dictionary that the output needs, and flags that go
/// together.
#[test]
fn dict_refusals() {
    let dir = tmp_dir();
    let d = test_dict(&dir);
    let data = payload(11, 100 << 10);
    fs::write(dir.join("x"), &data).unwrap();
    fs::write(dir.join("s.mz"), stream(&data, &d, true)).unwrap();
    fs::write(dir.join("o"), "old").unwrap();
    let small = "block size 8192 too small for a dictionary content of 32768 bytes";
    for cpu in ["1", "4"] {
        let args = [
            "c",
            "--dict",
            "d.mzd",
            "--block-size",
            "8K",
            "--cpu",
            cpu,
            "-o",
            "o",
        ];
        fail(mz(&dir, &args).arg("x"), small);
        let stdin = fs::File::open(dir.join("x")).unwrap();
        fail(mz(&dir, &args).arg("-").stdin(stdin), small);
    }
    assert_eq!(fs::read(dir.join("o")).unwrap(), b"old");

    for args in [
        &["c", "--dict", "d.mzd", "--dict.id", "-o", "d.mzd", "x"][..],
        &["c", "--dict", "d.mzd", "-o", "./d.mzd", "x"],
        &["c", "--block", "--dict", "d.mzd", "-o", "d.mzd", "x"],
        &["d", "--dict", "d.mzd", "-o", "d.mzd", "s.mz"],
        &[
            "d",
            "--cpu",
            "4",
            "--dict",
            "x.mzd,d.mzd",
            "-o",
            "d.mzd",
            "s.mz",
        ],
    ] {
        fs::write(dir.join("x.mzd"), d.as_bytes()).unwrap();
        fail(&mut mz(&dir, args), "would overwrite a --dict file");
        assert!(
            fs::read(dir.join("d.mzd")).unwrap() == d.as_bytes(),
            "{args:?}"
        );
    }
    // Streams that embed the dictionary don't need its file.
    for args in [
        &["c", "-q", "--rm", "--dict", "d.mzd", "--dict.id", "./d.mzd"][..],
        &["c", "-q", "--rm", "--block", "--dict", "d.mzd", "d.mzd"],
    ] {
        fail(
            &mut mz(&dir, args),
            "d.mzd, which decompressing the output needs",
        );
        assert!(
            fs::read(dir.join("d.mzd")).unwrap() == d.as_bytes(),
            "{args:?}"
        );
        assert!(!dir.join("d.mzd.mz").exists() && !dir.join("d.mzd.mzb").exists());
    }
    ok(&mut mz(
        &dir,
        &["c", "-q", "--rm", "--dict", "d.mzd", "d.mzd"],
    ));
    assert!(!dir.join("d.mzd").exists());
    ok(&mut mz(&dir, &["d", "-q", "d.mzd.mz"]));
    assert!(fs::read(dir.join("d.mzd")).unwrap() == d.as_bytes());

    for (args, want) in [
        (&["c", "--dict.id", "x"][..], "--dict.id: requires --dict"),
        (
            &["c", "--dict", "d.mzd", "--dict", "d.mzd", "x"],
            "takes one dictionary",
        ),
        (
            &["c", "--bench", "1", "--dict", "d.mzd", "x"],
            "does not take dictionaries",
        ),
        (
            &["d", "--bench", "1", "--dict.dir", ".", "s.mz"],
            "does not take dictionaries",
        ),
        (&["c", "--dict", "x", "x"], "dictionary x: minlz: "),
        (&["c", "--dict", "nofile", "x"], "dictionary nofile: "),
        // Go's mz has no -dict.dir to compress and no -dict.id to decompress.
        (&["c", "--dict.dir", ".", "x"], "--dict.dir: "),
        (
            &["d", "--dict", "d.mzd", "--dict.id", "s.mz"],
            "--dict.id: ",
        ),
        (
            &["c", "--dict", "", "--dict.id", "x"],
            "--dict.id: requires --dict",
        ),
    ] {
        fail(&mut mz(&dir, args), want);
    }
    // Empty values are none, as in Go.
    let s = ok(&mut mz(&dir, &["c", "--dict", "", "-c", "x"]));
    let mut got = Vec::new();
    Reader::new(&s[..]).read_to_end(&mut got).unwrap();
    assert!(got == data, "--dict \"\"");
    let args = ["cat", "--dict", "d.mzd", "--dict.dir", "", "s.mz"];
    assert!(ok(&mut mz(&dir, &args)) == data, "--dict.dir \"\"");
}

/// Go's mz (`MINLZ_GO_CMD`) decodes what Rust's writes with a dictionary, embedded or named,
/// and the other way round, also finding `<id>.mzd` next to the input, and seeking.
#[test]
fn go_mz_dict_cross() {
    let Some(go) = std::env::var_os("MINLZ_GO_CMD").map(PathBuf::from) else {
        return;
    };
    let rust = PathBuf::from(env!("CARGO_BIN_EXE_mz"));
    let dir = tmp_dir();
    let d = test_dict(&dir);
    let data = payload(12, 300 << 10);
    let n = data.len();
    fs::write(dir.join("x"), &data).unwrap();
    fs::create_dir_all(dir.join("by")).unwrap();
    fs::write(dir.join("by").join(dict_file(&d)), d.as_bytes()).unwrap();
    // Go's flag package takes one or two dashes, so both get the same flags, except for the
    // block size.
    for level in [&[][..], &["-1"], &["--classic"], &["--classic", "-3"]] {
        for (mode, ext) in [("embed", "mz"), ("id", "mz"), ("block", "mzb")] {
            let extra: &[&str] = match mode {
                "id" => &["--dict.id"],
                "block" => &["--block"],
                _ => &[],
            };
            let (r, g) = (format!("by/r.{ext}"), format!("by/g.{ext}"));
            for (bin, bs, out) in [(&rust, "--block-size=64K", &r), (&go, "-bs=64K", &g)] {
                let mut args =
                    [&["c", "-q", "--dict", "d.mzd", "--cpu", "4"], level, extra].concat();
                if mode != "block" {
                    args.push(bs);
                }
                ok(cmd(bin, &dir, &args).args(["-o", out, "x"]));
            }
            let what = format!("{level:?} {mode}");
            let dict: &[&str] = if mode == "embed" {
                &[]
            } else {
                &["--dict", "d.mzd"]
            };
            for (bin, file) in [(&go, &r), (&rust, &g)] {
                for cpu in ["1", "4"] {
                    let args = [&["d", "-c", "--cpu", cpu], dict, &[file]].concat();
                    let got = ok(&mut cmd(bin, &dir, &args));
                    assert!(got == data, "{what}: {} {args:?}", bin.display());
                }
                if mode == "block" {
                    continue;
                }
                // Found next to the input without --dict, and seeks through the index.
                for (args, want) in [
                    (&["d", "-c"][..], &data[..]),
                    (&["d", "-c", "--offset=100000"], &data[100000..]),
                    (&["d", "-c", "--tail=5000"], &data[n - 5000..]),
                ] {
                    let args = [args, &[file]].concat();
                    let got = ok(&mut cmd(bin, &dir, &args));
                    assert!(got == want, "{what}: {} {args:?}", bin.display());
                }
            }
        }
    }
}
