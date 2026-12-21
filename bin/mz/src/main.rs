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

//! `mz` — MinLZ command-line tool.
//!
//! Compresses and decompresses MinLZ streams (`.mz`) and single
//! blocks (`.mzb`); also supports verify, tail, seek by offset, and a
//! throughput benchmark mode.  Run `mz --help` for the full flag list.

mod args;
mod bench;
mod compress;
mod decompress;
mod dict;
mod enc_opts;
mod io_util;
mod tune;
mod verify;

use std::process::ExitCode;

use args::{Cli, Subcommand};

const USAGE: &str = "\
MinLZ compression tool.

Usage:
  mz c [options] <input>       Compress one file (or - for stdin).
  mz d [options] <input>       Decompress one file (or - for stdin).
  mz cat [options] <input>     Alias for `d -c` (decompress to stdout).
  mz tail [options] <input>    Alias for `d -c --tail=1K+nl`.  To follow a
                               growing file, use `mz cat --follow`.
  mz verify <input>            Read and validate; no output.
  mz bench [options] <input>   Repeat compress/decompress and report throughput.
  mz tune [options] <input...> Find the options of SIMD blocks that decode
                               fastest for their size.  `mz tune --help`
                               lists its options.

If no subcommand is given, the input filename's extension decides:
  *.mz / *.mzb  -> decompress
  anything else -> compress

Options (compress):
  -1, -2, -3          Level shortcut (fastest / balanced / smallest), SIMD
                      unless --classic.  Default: -2.
  --ultra             Compress the most, about 20 times slower than -3, up to
                      75 times on very compressible data.  Needs about 180 MB
                      of memory per thread with 8 MiB blocks, 125 MB with
                      --classic.  SIMD unless --classic.
  --level N           Same, explicit (1, 2 or 3).
  -xfast              Compress fastest, with a major compression loss.
                      SIMD unless --classic.
  -0                  Uncompressed; emit 0x01 chunks only (with --block, a
                      literal block).
  --classic           Write classic MinLZ blocks, which all MinLZ decoders
                      can read.  Without it, SIMD blocks are written, which
                      need a decoder for MinLZ format specification v1.1.
                      With --dict, both need v1.2.
  --simd.delta        Store SIMD literals as deltas, mainly for binary data.
                      Not with --classic, -0, -3 or --ultra, which decide
                      themselves.
  --enc.opts LIST     Options of SIMD blocks that trade size for decode speed,
                      comma-separated: noov=0-3, split=0-2, maxlen=0-3,
                      ent=0-6, opcost=0-4, near, shape, backref=0-3,
                      minmatch=0-5, nodelta, bigchunks, smallchunks, lits.
                      A key alone is step 1.  Of bigchunks and smallchunks,
                      the last applies.  Levels an option doesn't apply to
                      ignore it.  `mz tune` finds those that suit an input.
  --block-size N, -bs N
                      Max block size (default 8M).  Units: K, M, G accepted.
  --pad N             Pad total output to a multiple of N bytes.
  --block             Single-block mode (.mzb).  Loads entire input into memory.
  --index, --no-index Toggle seek-index appending (default: on).
  --dict FILE         Compress with the dictionary in FILE.  Streams include
                      it, so they decompress without the file.
  --dict.id           With --dict, streams only name the dictionary, so
                      decompressing them needs the dictionary file too.

Options (decompress):
  --offset SIZE       Seek to uncompressed offset before reading.  Stream
                      input needs an index.  Append `+nl` to advance to
                      the next newline (e.g. `--offset=4K+nl`).
  --tail SIZE         Emit only the last SIZE uncompressed bytes.  Same
                      `+nl` suffix supported.
  --follow            Re-open the input file when EOF is reached (like
                      `tail -f`).  Sleeps 1 s between retries.  Cannot
                      be combined with --tail / --bench / stdin.
  --dict FILE         Decompress with this dictionary.  Repeat it, or give a
                      comma-separated list, for several.
  --dict.dir DIR      Look for the dictionaries that streams need in DIR too.

Streams compressed with --dict.id need their dictionary: given with --dict,
or found as <id>.mzd next to the input, in the current directory, in
--dict.dir or in the directories of MZ_DICT_PATH, in this order.  Blocks
don't name their dictionary: give the one they were compressed with as their
only --dict.  See https://github.com/minio/minlz/blob/main/DICTIONARIES.md.

Common options:
  -c, --stdout        Write all output to stdout.
  -o, --output FILE   Write output to FILE.
  --rm                Delete source after success.
  -q, --quiet         Don't print progress.
  --verify            Read + validate without producing output (decompress).
                      Or, for compress, re-decode in parallel and check.
  --bench N           Run N rounds, repeating each step for at least a
                      second; print the runs, time per run and throughput of
                      each step, then the best throughput.  Not with
                      dictionaries.
  --threads N, --cpu N
                      Worker-thread count (default: available_parallelism()).
                      `1` forces the single-threaded path.
  -h, --help          Print this help and exit.
";

fn main() -> ExitCode {
    let argv: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    // As in Go, tune has a flag set of its own, after the CPU toggles that all commands take.
    let args: Vec<String> = argv
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    if let Ok((cpu_off, n)) = args::leading_cpu_flags(&args)
        && args.get(n).is_some_and(|a| a == "tune")
    {
        return tune::main(&args[n + 1..], cpu_off);
    }
    let cli = match args::parse(argv) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("\nERROR: {e}");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    if cli.options.help {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    minlz::cpu::disable(cli.options.cpu_off);
    let result = run(cli);
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("\nERROR: {e}");
            io_util::remove_output();
            ExitCode::from(2)
        }
    }
}

fn run(cli: Cli) -> std::io::Result<()> {
    match cli.subcommand {
        Subcommand::Compress => compress::run(cli.options, cli.input),
        Subcommand::Decompress => decompress::run(cli.options, cli.input),
        Subcommand::Verify => verify::run(cli.options, cli.input),
        Subcommand::Bench => bench::run(cli.options, cli.input),
    }
}
