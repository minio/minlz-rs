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

//! `mz tune`, as Go's `TestTune`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn mz(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mz"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mz")
}

/// Runs mz in dir, which must succeed, and returns its stdout and stderr.
fn mz_ok(dir: &Path, args: &[&str]) -> (String, String) {
    let out = mz(dir, args);
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    );
    assert!(
        out.status.success(),
        "mz {args:?}: {}\n{stdout}{stderr}",
        out.status
    );
    (stdout, stderr)
}

/// Runs mz in dir, which must exit with code 2, with want in its output.
fn mz_fail(dir: &Path, want: &str, args: &[&str]) {
    let out = mz(dir, args);
    let all = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.code() == Some(2) && all.contains(want),
        "mz {args:?}: {}, want exit code 2 and {want:?} in:\n{all}",
        out.status
    );
}

fn tmp_dir() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("mz_tune_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// Go's `testDictRecords`: JSON records.
fn records(seed: u32, n: u32) -> Vec<u8> {
    (seed..seed + n)
        .map(|v| {
            format!(
                "{{\"login\":\"user{v}\",\"id\":{},\"type\":\"User\",\"site_admin\":{},\"name\":\"Some Name {}\",\"bio\":\"text {}\"}}\n",
                v * 7919,
                v % 3 == 0,
                v % 17,
                v % 5
            )
        })
        .collect::<String>()
        .into_bytes()
}

/// Reports whether s is an `--enc.opts` value as tune prints it.
fn enc_opts(s: &str) -> bool {
    const KEYS: [&str; 13] = [
        "noov",
        "split",
        "maxlen",
        "ent",
        "opcost",
        "near",
        "shape",
        "backref",
        "minmatch",
        "nodelta",
        "bigchunks",
        "smallchunks",
        "lits",
    ];
    s == "(none)"
        || s.split(',').all(|kv| {
            let (k, v) = kv.split_once('=').unwrap_or((kv, "1"));
            KEYS.contains(&k) && v.parse::<u8>().is_ok_and(|n| n > 0)
        })
}

#[test]
fn tune() {
    let dir = tmp_dir();
    std::fs::write(dir.join("x"), records(0, 5000)).unwrap();
    // The default prints the first row and at most one per size cost: 0.25 to 32% and -max.
    // -all also climbs without a beam. The default runs with -v, whose steps are checked below.
    let mut verbose = String::new();
    for all in [false, true] {
        let mut args = vec![
            "tune", "-v", "-time", "1ms", "-bs", "64K", "-bs.min", "16K", "-level", "xfast,2",
            "-min", "0", "-max", "20", "x",
        ];
        if all {
            args.splice(1..2, ["-all", "-beam", "1"]);
        }
        let (out, stderr) = mz_ok(&dir, &args);
        if !all {
            verbose = stderr;
        }
        // The rows of the table after its header: no row is larger without decoding faster.
        let table = out
            .split_once("-enc.opts\n")
            .and_then(|(_, t)| t.split_once("\nTo use a row, copy its last column into mz c, leaving -enc.opts out for (none), for example:\n$ mz "));
        let Some((table, example)) = table else {
            panic!("no table:\n{out}");
        };
        let (mut rows, mut last_size, mut last_dec) = (0, 0.0, 0.0);
        let mut ex = Vec::new();
        for line in table.lines() {
            let mut f: Vec<&str> = line.split_whitespace().collect();
            // An encode the timer doesn't tell from none prints no speed, which -time 1ms allows.
            if f.len() == 9 && f[6] == "-" {
                f.insert(7, "");
            }
            assert_eq!(f.len(), 10, "row {line:?}:\n{out}");
            let size: f64 = f[1].trim_end_matches('%').parse().unwrap();
            let dec: f64 = f[3].parse().unwrap();
            // Rows that the race finds faster can print the same rounded speed.
            assert!(
                rows == 0 || size >= last_size && dec >= last_dec,
                "-all {all}: row {line:?} after size {last_size:.2}%, decode {last_dec:.0} MB/s"
            );
            assert!(
                ["16K", "32K", "64K"].contains(&f[8]),
                "-all {all}: row {line:?}: block size"
            );
            assert!(enc_opts(f[9]), "-all {all}: row {line:?}: options");
            if rows <= 2 {
                ex = f.iter().map(|s| s.to_string()).collect();
            }
            (rows, last_size, last_dec) = (rows + 1, size, dec);
        }
        // A single row is a correct result: the final timing can find no row faster than the
        // first. The unit tests check the rows picked by size.
        assert!(
            rows >= 1 && (all || rows <= 10),
            "-all {all}: {rows} rows:\n{out}"
        );
        // The example under the table compresses the input with the third row.
        let mut want = format!("c -{} -bs={}", ex[0], ex[8]);
        if ex[9] != "(none)" {
            want += &format!(" -enc.opts={}", ex[9]);
        }
        want += " x";
        assert_eq!(example.trim(), want, "-all {all}:\n{out}");
        if !all {
            mz_ok(&dir, &want.split_whitespace().collect::<Vec<_>>());
        }
    }

    // -v prints every combination tried. Each is timed once per level: reached again, it keeps
    // that timing.
    let (mut timed, mut again, mut passed) = (HashSet::new(), 0, 0);
    // A round that skipped tries and found no step is tried again with all before the climb
    // ends.
    let (mut skipped, mut stepped, mut all) = (HashSet::new(), HashSet::new(), HashSet::new());
    let mut named = HashSet::new();
    // Each level tells why it is done, in the round after its last step.
    let (mut done_at, mut last_step) = (HashMap::new(), HashMap::<String, u32>::new());
    for line in verbose.lines() {
        let line = line[line.rfind('\r').map_or(0, |i| i + 1)..].trim();
        let Some((level, rest)) = line.strip_prefix("level ").and_then(|l| l.split_once(' '))
        else {
            continue;
        };
        if let Some(level) = level.strip_suffix(',') {
            let Some((round, what)) = rest.split_once(": ") else {
                continue;
            };
            let r = format!("{level} {round}");
            if what.starts_with("tried less often:") {
                skipped.insert(r);
            } else if what == "no step; trying all" {
                all.insert(r);
            } else if what.starts_with("done: ") {
                let n: u32 = round.strip_prefix("step ").unwrap().parse().unwrap();
                done_at.insert(level.to_string(), n);
            } else {
                // Steps name their combination, and the one of the round before that they
                // continue unless it has their letter.
                let s = round
                    .strip_prefix("step ")
                    .unwrap_or_else(|| panic!("step {round:?}"));
                let (name, from) = match s.split_once(" (from ") {
                    Some((name, from)) => (name, from.strip_suffix(')').map(String::from)),
                    None => (s, None),
                };
                let digits = name
                    .find(|c: char| !c.is_ascii_digit())
                    .unwrap_or(name.len());
                let (n, letters) = name.split_at(digits);
                let n: u32 = n.parse().unwrap_or_else(|_| panic!("step {round:?}"));
                assert!(
                    !letters.is_empty() && letters.chars().all(|c| c.is_ascii_lowercase()),
                    "step {round:?}"
                );
                stepped.insert(format!("{level} step {n}"));
                named.insert(format!("{level} {name}"));
                let from = from.or_else(|| (n > 1).then(|| format!("{}{letters}", n - 1)));
                let last = last_step.entry(level.to_string()).or_default();
                *last = (*last).max(n);
                if let Some(from) = from {
                    assert!(
                        named.contains(&format!("{level} {from}")),
                        "{level} {round} continues no step:\n{verbose}"
                    );
                }
            }
            continue;
        }
        let label = rest.split_once(" size ").map_or(rest, |(l, _)| l);
        let key = format!("{level} {}", label.trim());
        if line.ends_with("(timed before)") {
            again += 1;
        } else {
            assert!(timed.insert(key.clone()), "{key} timed twice:\n{verbose}");
            // A try that qualifies or nearly does is timed in more passes at once, as one.
            if line.ends_with(", timed again)") {
                passed += 1;
            }
        }
    }
    for r in &skipped {
        assert!(
            stepped.contains(r) || all.contains(r),
            "level {r}: no step, and not tried again with all:\n{verbose}"
        );
    }
    assert_eq!(
        done_at.len(),
        2,
        "levels that tell they are done:\n{verbose}"
    );
    for (level, n) in &done_at {
        let last = last_step.get(level).copied().unwrap_or(0);
        assert_eq!(
            *n,
            last + 1,
            "level {level} done at step {n}, after step {last}:\n{verbose}"
        );
    }
    assert!(passed > 0, "no try timed again:\n{verbose}");
    eprintln!(
        "{} combinations timed, {again} reached again, {passed} timed again at once; {} rounds skipped tries, {} tried again with all",
        timed.len(),
        skipped.len(),
        all.len()
    );

    // Options don't change stored blocks, which tune tells.
    let mut x = 1u64;
    let rnd: Vec<u8> = (0..128 << 10)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        })
        .collect();
    std::fs::write(dir.join("rnd"), rnd).unwrap();
    let (out, _) = mz_ok(
        &dir,
        &[
            "tune", "-time", "1ms", "-bs", "64K", "-bs.min", "32K", "-level", "xfast", "rnd",
        ],
    );
    assert!(out.contains("doesn't compress"), "random input:\n{out}");
    // As in Go, the CPU toggles go before tune. The example names the files a wildcard
    // matched, as mz c doesn't expand it.
    let (out, _) = mz_ok(
        &dir,
        &[
            "-avx512=false",
            "tune",
            "-q",
            "-time",
            "1ms",
            "-bs",
            "64K",
            "-bs.min",
            "64K",
            "-level",
            "xfast",
            "-min",
            "50",
            "?",
        ],
    );
    assert!(
        out.contains("Decoders: ") && !out.contains("AVX-512") && out.trim_end().ends_with(" x"),
        "-avx512=false, ?:\n{out}"
    );
    mz_fail(&dir, "is not a decoder", &["tune", "-tiers", "neon", "x"]);
    mz_fail(
        &dir,
        "is not a decoder",
        &["-avx512=false", "tune", "-tiers", "avx512", "x"],
    );
    mz_fail(&dir, "unknown -level", &["tune", "-level", "5", "x"]);
    mz_fail(
        &dir,
        "-bs.min out of range",
        &["tune", "-bs", "1M", "-bs.min", "2M", "x"],
    );
}
