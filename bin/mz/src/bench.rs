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

//! Bench subcommand: repeat compress + decompress on `<input>` and print
//! throughput.  Output format mirrors Go's `cmd/mz c --bench N` so a quick
//! `diff` against the Go binary is possible.

use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use minlz::stream::{MtWriterBuilder, Reader, WriterBuilder};

use crate::args::Options;
use crate::io_util::{mb_per_sec, open_input, resolve_threads};

pub fn run(opts: Options, input: Option<PathBuf>) -> io::Result<()> {
    run_inner(&opts, input.as_deref(), BenchMode::Both)
}

/// Compress-only bench, invoked by `mz c --bench N`.
pub fn run_compress(opts: &Options, input: &std::path::Path) -> io::Result<()> {
    run_inner(opts, Some(input), BenchMode::Compress)
}

/// Decompress-only bench, invoked by `mz d --bench N`.
pub fn run_decompress(opts: &Options, input: &std::path::Path) -> io::Result<()> {
    run_inner(opts, Some(input), BenchMode::Decompress)
}

enum BenchMode {
    Compress,
    Decompress,
    Both,
}

fn run_inner(opts: &Options, input: Option<&std::path::Path>, mode: BenchMode) -> io::Result<()> {
    let input = input.ok_or_else(|| io::Error::other("no input file given"))?;
    let n = opts.bench_n.unwrap_or(5);
    let (mut src, _) = open_input(input)?;
    let mut data = Vec::new();
    src.read_to_end(&mut data)?;
    if !opts.quiet {
        eprintln!("Reading {}... ({} bytes)", input.display(), data.len());
    }

    let need_decode_loop = matches!(mode, BenchMode::Decompress | BenchMode::Both) || opts.verify;
    let need_encode_loop = matches!(mode, BenchMode::Compress | BenchMode::Both);
    let threads = resolve_threads(opts.threads).get();
    let block_size = opts
        .block_size
        .unwrap_or(crate::compress::CLI_DEFAULT_BLOCK_SIZE);
    let st_builder = || {
        let b = WriterBuilder::new()
            .block_size(block_size)
            .encode_options(opts.enc_opts);
        match opts.level {
            Some(level) => b.level(level),
            None => b.uncompressed(),
        }
    };
    let mt_builder = || {
        let b = MtWriterBuilder::new()
            .block_size(block_size)
            .concurrency(threads)
            .encode_options(opts.enc_opts);
        match opts.level {
            Some(level) => b.level(level),
            None => b.uncompressed(),
        }
    };

    // For decompress-only mode, the input IS the compressed stream — skip
    // the pre-encode + verify-roundtrip step entirely.
    let mut verify_buf: Vec<u8>;
    if matches!(mode, BenchMode::Decompress) {
        verify_buf = data.clone();
    } else {
        // Pre-encode once for the decode loop to verify byte-equality
        // without burning the entire iter budget on encode/decode
        // interleaving.
        verify_buf = Vec::with_capacity(data.len());
        if threads <= 1 {
            let mut w = st_builder().build(&mut verify_buf)?;
            w.write_all(&data)?;
            let _ = w.finish()?;
        } else {
            let mut w = mt_builder().build(std::mem::take(&mut verify_buf))?;
            w.write_all(&data)?;
            verify_buf = w.finish()?;
        }
        if opts.verify {
            let mut dec_verify = Vec::with_capacity(data.len());
            Reader::new(&verify_buf[..]).read_to_end(&mut dec_verify)?;
            if dec_verify != data {
                return Err(io::Error::other("bench: decoded content mismatch"));
            }
        }
    }
    let encoded_size = verify_buf.len() as u64;
    let uncompressed_size = if matches!(mode, BenchMode::Decompress) {
        // For decompress, the input bytes are compressed; the "data size"
        // for throughput is the decoded output size.  We don't know it
        // until we decode at least once.
        let mut probe = Vec::with_capacity(data.len() * 2);
        Reader::new(&verify_buf[..]).read_to_end(&mut probe)?;
        probe.len() as u64
    } else {
        data.len() as u64
    };

    let unit = bench_unit();
    let mut buf = Vec::with_capacity(verify_buf.len());
    let mut best_enc_mbps: f64 = 0.0;
    let mut best_dec_mbps: f64 = 0.0;
    let mut last_enc_size: u64 = encoded_size;
    for i in 0..n {
        let mut steps = Vec::new();
        if need_encode_loop {
            // In ST mode the writer borrows `buf`; in MT mode it owns it until `finish`.
            let (mbps, step) = time_step("enc", unit, data.len() as u64, || {
                buf.clear();
                if threads <= 1 {
                    let mut w = st_builder().build(&mut buf)?;
                    w.write_all(&data)?;
                    let _ = w.finish()?;
                } else {
                    let mut w = mt_builder().build(std::mem::take(&mut buf))?;
                    w.write_all(&data)?;
                    buf = w.finish()?;
                }
                Ok(())
            })?;
            last_enc_size = buf.len() as u64;
            best_enc_mbps = best_enc_mbps.max(mbps);
            steps.push(step);
            if opts.verify {
                // Re-decode and compare; matches Go's `c --bench --verify`.
                let mut dec = Vec::with_capacity(data.len());
                Reader::new(&buf[..]).read_to_end(&mut dec)?;
                if dec != data {
                    return Err(io::Error::other("bench: verify mismatch"));
                }
            }
        }

        if need_decode_loop {
            let (name_a, name_b) = if threads > 1 {
                ("dec(st)", "dec(mt)")
            } else {
                ("dec(read)", "dec(bufread)")
            };
            // Decode (a): single-threaded io::copy → io::sink().
            let (a, step_a) = time_step(name_a, unit, uncompressed_size, || {
                let n_dec_a = io::copy(&mut Reader::new(&verify_buf[..]), &mut io::sink())?;
                if n_dec_a != uncompressed_size {
                    return Err(io::Error::other("bench: decoded length mismatch"));
                }
                Ok(())
            })?;
            // Decode (b): in MT mode, decode_concurrent → sink; in ST
            // mode, BufRead::fill_buf loop (skip the read→buf memcpy).
            let (b, step_b) = time_step(name_b, unit, uncompressed_size, || {
                let mut reader = Reader::new(&verify_buf[..]);
                let n_dec_b: u64 = if threads > 1 {
                    reader.decode_concurrent(io::sink(), threads)?.bytes_written
                } else {
                    let mut acc: u64 = 0;
                    loop {
                        let chunk_len = {
                            let buf = reader.fill_buf()?;
                            if buf.is_empty() {
                                break;
                            }
                            buf.len()
                        };
                        acc += chunk_len as u64;
                        reader.consume(chunk_len);
                    }
                    acc
                };
                if n_dec_b != uncompressed_size {
                    return Err(io::Error::other("bench: alt-decode length mismatch"));
                }
                Ok(())
            })?;
            best_dec_mbps = best_dec_mbps.max(a.max(b));
            steps.extend([step_a, step_b]);
        }

        if !opts.quiet {
            let pct = 100.0 * last_enc_size as f64 / uncompressed_size as f64;
            let ratio = uncompressed_size as f64 / last_enc_size as f64;
            eprintln!(
                "iter {}/{}: {} -> {} [{:.02}% {:.03}:1]; {}",
                i + 1,
                n,
                uncompressed_size,
                last_enc_size,
                pct,
                ratio,
                steps.join(", "),
            );
        }
    }
    if !opts.quiet {
        let mut parts = Vec::<String>::new();
        if need_encode_loop {
            parts.push(format!("enc {best_enc_mbps:.01}MB/s"));
        }
        if need_decode_loop {
            parts.push(format!("dec {best_dec_mbps:.01}MB/s"));
        }
        parts.push(format!(
            "ratio {:.03}:1",
            uncompressed_size as f64 / last_enc_size as f64
        ));
        eprintln!("best: {}", parts.join(", "));
    }
    Ok(())
}

/// The least time of each timed step, Go's `benchUnit`: one run of a small input takes
/// milliseconds, which noise and the timer's resolution skew. The tests, which only check that
/// benchmarks run, shorten it with `MZ_TEST_BENCH_UNIT_MS`, as Go's tests do.
fn bench_unit() -> Duration {
    std::env::var("MZ_TEST_BENCH_UNIT_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or(Duration::from_secs(1), Duration::from_millis)
}

/// Runs `f` until it has run for at least `unit`, and at least once, and returns the number of
/// runs and the time of each (Go's `timeRuns`).
fn time_runs(unit: Duration, mut f: impl FnMut() -> io::Result<()>) -> io::Result<(u32, Duration)> {
    let start = Instant::now();
    let mut n = 0;
    while n == 0 || start.elapsed() < unit {
        f()?;
        n += 1;
    }
    Ok((n, start.elapsed() / n))
}

/// The time of each of `n` runs, rounded to microseconds, after `n` if more than one (Go's
/// `runsString`).
fn runs_string(n: u32, each: Duration) -> String {
    let each = go_duration(Duration::from_micros(
        ((each.as_nanos() + 500) / 1000) as u64,
    ));
    if n > 1 { format!("{n} x {each}") } else { each }
}

/// `d` as Go's `time.Duration.String` prints it. Below a minute, `Debug` picks the same unit and
/// fraction; from a minute, Go adds minutes and hours.
pub(crate) fn go_duration(d: Duration) -> String {
    let s = d.as_secs();
    if d.is_zero() {
        return "0s".into();
    } else if s < 60 {
        return format!("{d:?}");
    }
    let frac = format!(".{:09}", d.subsec_nanos());
    let frac = frac.trim_end_matches('0').trim_end_matches('.');
    let h = (s >= 3600).then(|| format!("{}h", s / 3600));
    format!("{}{}m{}{frac}s", h.unwrap_or_default(), s / 60 % 60, s % 60)
}

/// Times `f` with [`time_runs`], and returns its speed on `bytes` and the step as printed: its
/// name, runs and the time of each, and speed.
fn time_step(
    name: &str,
    unit: Duration,
    bytes: u64,
    f: impl FnMut() -> io::Result<()>,
) -> io::Result<(f64, String)> {
    let (runs, each) = time_runs(unit, f)?;
    let mbps = mb_per_sec(bytes, each);
    Ok((
        mbps,
        format!("{name} {}, {mbps:.01}MB/s", runs_string(runs, each)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_string_as_go() {
        let t = Duration::from_nanos(1_690_400);
        assert_eq!(runs_string(1, t), "1.69ms");
        assert_eq!(runs_string(592, t), "592 x 1.69ms");
        assert_eq!(runs_string(2, Duration::from_nanos(845_499)), "2 x 845µs");
        assert_eq!(runs_string(2, Duration::from_nanos(845_500)), "2 x 846µs");
        assert_eq!(
            runs_string(1, Duration::from_nanos(1_234_567_890)),
            "1.234568s"
        );
        assert_eq!(runs_string(3, Duration::from_nanos(400)), "3 x 0s");
    }

    /// Rows of Go's `durationTests`, and more from a minute up.
    #[test]
    fn go_duration_as_go() {
        const MIN: u64 = 60_000_000_000;
        for (ns, want) in [
            (0, "0s"),
            (1, "1ns"),
            (1_100, "1.1µs"),
            (2_200_000, "2.2ms"),
            (3_300_000_000, "3.3s"),
            (4 * MIN + 5_000_000_000, "4m5s"),
            (4 * MIN + 5_001_000_000, "4m5.001s"),
            (5 * 60 * MIN + 6 * MIN + 7_001_000_000, "5h6m7.001s"),
            (8 * MIN + 1, "8m0.000000001s"),
            (MIN, "1m0s"),
            (65_500_000_000, "1m5.5s"),
            (60 * MIN, "1h0m0s"),
        ] {
            assert_eq!(go_duration(Duration::from_nanos(ns)), want, "{ns}");
        }
    }

    #[test]
    fn time_runs_lasts_unit() {
        let mut calls = 0;
        let (n, _) = time_runs(Duration::ZERO, || {
            calls += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!((n, calls), (1, 1));

        let (unit, start, mut calls) = (Duration::from_millis(20), Instant::now(), 0);
        let (n, each) = time_runs(unit, || {
            calls += 1;
            Ok(())
        })
        .unwrap();
        let elapsed = start.elapsed();
        assert!(
            elapsed >= unit && n == calls && each * n <= elapsed,
            "{n} x {each:?}"
        );

        let mut calls = 0;
        let err = time_runs(unit, || {
            calls += 1;
            Err(io::Error::other("stop"))
        });
        assert!(err.is_err() && calls == 1);
    }
}
