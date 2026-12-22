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

//! `mz tune`: finds the options of SIMD blocks that decode fastest for their size, and the block
//! size, as Go's `mz tune` (`cmd/mz/tune.go`), whose search and output it follows. Built for
//! wasm32, it times the decoder of the runtime that runs it.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, IsTerminal, Read};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use minlz::{Level, MAX_BLOCK_SIZE, cpu};

use crate::args::parse_size;
use crate::bench::go_duration;
use crate::enc_opts::{KEYS, Steps};

const N: usize = KEYS.len();

/// What tells points of a level apart: their options and block size.
type Key = (Steps, usize);

/// The blocks of a point, shared by its copies.
type Blocks = Arc<Vec<Vec<u8>>>;

const ABOUT: &str = "\
Finds the options of SIMD blocks that make the input decode fastest for their size,
on this CPU, and the block size of streams: smaller blocks may decode faster.
For each of -level it starts without options, in blocks of -bs, and takes one
step at a time: an option step, or half the block size, the one that gains the
most decode speed for its size, while a step gains at least -min percent, and
then tells why it stopped. It also
drops options and halvings that stopped paying, and follows the -beam best steps
at a time, as 1a, 1b and so on: 2a (from 1b) continues 1b, and a step without
\"from\" continues the one of its letter. Of the encodings that no other beats on
both size and decode speed, it prints the fastest within a size cost of 0.25, 0.5,
1, 2, 4, 8, 16 and 32% and -max over the smallest, with their 'mz c' options.
These are timed again for the table, each against the level without options,
which +size and +decode are against (the smallest, with more levels); a row that
then decodes less than half of -min percent faster than the row before it is
dropped.
Enter stops the search and prints the table of the steps taken so far, where
the input of mz is a terminal; Ctrl-C exits.

Decode speeds are timed on one thread, on one CPU where the system allows;
other CPUs may differ. Built for wasm32,
mz times the decoder of the runtime that runs it.
Wildcards are accepted. The input is read in the order given.

Options:
";

fn usage() -> String {
    format!(
        "{ABOUT}  -all
    \tPrint every encoding that no other beats on both size and decode speed, not only the fastest within each size cost
  -beam int
    \tCombinations to climb from at a time. More can find options that only pay together, in as many times the time (default 2)
  -bs string
    \tThe largest block size, as with 'mz c' (default \"8M\")
  -bs.min string
    \tThe smallest block size to try: halves of -bs down to this. Smaller blocks are larger and may decode faster (default \"1M\")
  -cpu int
    \tMaximum number of threads to encode with (default {})
  -help
    \tDisplay help
  -level string
    \tCompression levels to tune: xfast, 1, 2, 3 or ultra as the options of 'mz c', comma-separated (default \"2\")
  -max float
    \tThe largest size increase in percent, against the level without options, to try (default 50)
  -min float
    \tThe least decode speed gain in percent a step must give (default 2)
  -passes int
    \tTimes a try that qualifies, or nearly does, is timed, each keeping its best speed. 1 times it once (default 2)
  -q\tDon't print progress
  -sample string
    \tTune on the first this many bytes of the input. 0 takes all of it (default \"128M\")
  -tiers string
    \tDecoders to time, comma-separated: avx512, avx2. By default the one this CPU uses. With both, steps go by the geometric mean of their speeds
  -time duration
    \tThe least time of a decode sample. Longer is more precise (default 125ms)
  -v\tPrint every step tried

Usage: mz tune [options] <input...>
",
        default_cpus()
    )
}

fn default_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// The flags of `mz tune`, as Go's flag set takes them.
struct Flags {
    level: String,
    bs: String,
    bs_min: String,
    sample: String,
    tiers: String,
    min: f64,
    max: f64,
    time: Duration,
    passes: i64,
    cpu: i64,
    verbose: bool,
    quiet: bool,
    all: bool,
    beam: i64,
    help: bool,
}

/// Parses args as Go's flag package: `-name value`, `-name=value` or `--name`, a bool flag
/// alone; flags end at the first other argument, or after `--`. Returns the flags and inputs.
fn parse_flags(args: &[String]) -> Result<(Flags, Vec<String>), String> {
    let mut f = Flags {
        level: "2".into(),
        bs: "8M".into(),
        bs_min: "1M".into(),
        sample: "128M".into(),
        tiers: String::new(),
        min: 2.0,
        max: 50.0,
        time: Duration::from_millis(125),
        passes: 2,
        cpu: default_cpus() as i64,
        verbose: false,
        quiet: false,
        all: false,
        beam: 2,
        help: false,
    };
    let mut i = 0;
    while let Some(a) = args.get(i) {
        let Some(rest) = a.strip_prefix('-').filter(|r| !r.is_empty()) else {
            break;
        };
        i += 1;
        let rest = rest.strip_prefix('-').unwrap_or(rest);
        if rest.is_empty() {
            break;
        }
        if rest.starts_with(['-', '=']) {
            return Err(format!("bad flag syntax: {a}"));
        }
        let (name, val) = match rest.split_once('=') {
            Some((n, v)) => (n, Some(v)),
            None => (rest, None),
        };
        let bad = |v: &str| format!("invalid value {v:?} for flag -{name}: parse error");
        let on = || {
            val.map_or(Some(true), go_bool).ok_or_else(|| {
                let v = val.unwrap_or("");
                format!("invalid boolean value {v:?} for -{name}: parse error")
            })
        };
        match name {
            "v" => f.verbose = on()?,
            "q" => f.quiet = on()?,
            "all" => f.all = on()?,
            "help" => f.help = on()?,
            // As in Go's flag package, an -h it doesn't define asks for help, whatever its value.
            "h" => f.help = true,
            "level" | "bs" | "bs.min" | "sample" | "tiers" | "min" | "max" | "time" | "passes"
            | "cpu" | "beam" => {
                let val = match val {
                    Some(v) => v.to_string(),
                    None => {
                        i += 1;
                        args.get(i - 1)
                            .ok_or_else(|| format!("flag needs an argument: -{name}"))?
                            .clone()
                    }
                };
                let int = |v: &str| go_int(v).ok_or_else(|| bad(v));
                let float = |v: &str| v.parse::<f64>().map_err(|_| bad(v));
                match name {
                    "level" => f.level = val,
                    "bs" => f.bs = val,
                    "bs.min" => f.bs_min = val,
                    "sample" => f.sample = val,
                    "tiers" => f.tiers = val,
                    "min" => f.min = float(&val)?,
                    "max" => f.max = float(&val)?,
                    "time" => f.time = go_duration_value(&val).ok_or_else(|| bad(&val))?,
                    "passes" => f.passes = int(&val)?,
                    "cpu" => f.cpu = int(&val)?,
                    _ => f.beam = int(&val)?,
                }
            }
            _ => return Err(format!("flag provided but not defined: -{name}")),
        }
    }
    Ok((f, args[i..].to_vec()))
}

/// Go's `strconv.ParseBool`.
fn go_bool(s: &str) -> Option<bool> {
    match s {
        "1" | "t" | "T" | "TRUE" | "true" | "True" => Some(true),
        "0" | "f" | "F" | "FALSE" | "false" | "False" => Some(false),
        _ => None,
    }
}

/// Go's `strconv.ParseInt(s, 0, 64)`, as Go's flag package takes ints: decimal, or hex, octal
/// or binary by their prefix, and octal with a leading 0.
fn go_int(s: &str) -> Option<i64> {
    let (neg, s) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    let (radix, digits) = match s.get(..2) {
        Some("0x" | "0X") => (16, &s[2..]),
        Some("0o" | "0O") => (8, &s[2..]),
        Some("0b" | "0B") => (2, &s[2..]),
        _ if s.len() > 1 && s.starts_with('0') => (8, &s[1..]),
        _ => (10, s),
    };
    if digits.starts_with(['+', '-']) {
        return None;
    }
    let n = i64::from_str_radix(digits, radix).ok()?;
    Some(if neg { -n } else { n })
}

/// Go's `time.ParseDuration`, such as `125ms` or `1m30s`. A negative duration is zero, which
/// `-time` refuses, as Go's mz does.
fn go_duration_value(s: &str) -> Option<Duration> {
    let (neg, mut rest) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    match rest {
        "" => return None,
        "0" => return Some(Duration::ZERO),
        _ => {}
    }
    let mut secs = 0.0;
    while !rest.is_empty() {
        let n = rest
            .find(|c: char| !c.is_ascii_digit() && c != '.')
            .unwrap_or(rest.len());
        let (num, tail) = rest.split_at(n);
        let u = tail
            .find(|c: char| c.is_ascii_digit() || c == '.')
            .unwrap_or(tail.len());
        let (unit, tail) = tail.split_at(u);
        let scale = match unit {
            "ns" => 1e-9,
            "us" | "µs" | "μs" => 1e-6,
            "ms" => 1e-3,
            "s" => 1.0,
            "m" => 60.0,
            "h" => 3600.0,
            _ => return None,
        };
        secs += num.parse::<f64>().ok().filter(|_| num != ".")? * scale;
        rest = tail;
    }
    // Go's durations end at 2^63-1 ns, about 292 years.
    if secs > i64::MAX as f64 / 1e9 {
        return None;
    }
    match neg {
        true => Some(Duration::ZERO),
        false => Duration::try_from_secs_f64(secs).ok(),
    }
}

/// Runs `mz tune` with args, which follow `tune`, with the `minlz::cpu` features of cpu_off
/// turned off, as Go's `-avx2/-avx512/-neon=false` before `tune` do.
pub fn main(args: &[String], cpu_off: u32) -> ExitCode {
    let (flags, inputs) = match parse_flags(args) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("{e}\n{}", usage());
            return ExitCode::from(2);
        }
    };
    if flags.help {
        eprint!("{}", usage());
        return ExitCode::SUCCESS;
    }
    if inputs.is_empty() {
        eprint!("{}", usage());
        return ExitCode::from(1);
    }
    match run(flags, &inputs, cpu_off) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("\nERROR: {e}");
            ExitCode::from(2)
        }
    }
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into())
}

/// The SIMD level of an `mz c` level option (Go's `dictLevel`).
fn simd_level(name: &str) -> io::Result<Level> {
    Ok(match name {
        "xfast" | "-1" => Level::SuperFastSimd,
        "1" => Level::FastestSimd,
        "2" => Level::BalancedSimd,
        "3" => Level::SmallestSimd,
        "ultra" | "4" => Level::UltraSimd,
        _ => {
            return Err(invalid(format!(
                "unknown -level {name:?}: must be xfast, 1, 2, 3 or ultra"
            )));
        }
    })
}

fn size(flag: &str, s: &str) -> io::Result<usize> {
    parse_size(s)
        .ok()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid(format!("-{flag}: invalid size {s:?}")))
}

fn run(f: Flags, inputs: &[String], cpu_off: u32) -> io::Result<()> {
    let mut names: Vec<(Level, String)> = Vec::new();
    for name in f.level.split(',').map(str::trim) {
        let l = simd_level(name)?;
        if !names.iter().any(|n| n.0 == l) {
            names.push((l, name.to_string()));
        }
    }
    let bs = size("bs", &f.bs)?;
    // As mz c takes them: powers of two from 4K.
    if !(4 << 10..=MAX_BLOCK_SIZE).contains(&bs) || !bs.is_power_of_two() {
        return Err(invalid(format!(
            "-bs: must be a power of two from 4K to {MAX_BLOCK_SIZE}"
        )));
    }
    let bs_min = size("bs.min", &f.bs_min)?;
    if bs_min < 4 << 10 || bs_min > bs || !bs_min.is_power_of_two() {
        return Err(invalid(
            "-bs.min out of range: must be a power of two from 4K to -bs",
        ));
    }
    let limit = size("sample", &f.sample)?;
    if f.time.is_zero() || f.cpu < 1 || f.beam < 1 || f.min < 0.0 || f.max < 0.0 || f.passes < 1 {
        return Err(invalid(
            "-time, -cpu, -beam and -passes must be positive, -min and -max not negative",
        ));
    }
    cpu::disable(cpu_off);
    let mut tiers = Vec::new();
    for tier in f.tiers.split(',').map(str::trim) {
        match tier {
            "" if f.tiers.is_empty() => tiers.push(""),
            "avx512" if cpu::has(cpu::AVX512) => tiers.push("avx512"),
            "avx2" if cpu::has(cpu::AVX2) => tiers.push("avx2"),
            _ => {
                return Err(invalid(format!(
                    "-tiers: {tier:?} is not a decoder this CPU has"
                )));
            }
        }
    }

    let (mut data, mut files) = (Vec::new(), Vec::new());
    // The files, which the example under the table names, as mz c doesn't expand wildcards.
    let inputs = expand_files(inputs)?;
    for file in &inputs {
        if limit > 0 && data.len() >= limit {
            break;
        }
        // As in Go, "-" is a file.
        let r = File::open(file).map_err(|e| io::Error::new(e.kind(), format!("{file}: {e}")))?;
        let left = match limit {
            0 => u64::MAX,
            _ => (limit - data.len()) as u64,
        };
        r.take(left).read_to_end(&mut data)?;
        files.push(file.as_str());
    }
    if data.is_empty() {
        return Err(io::Error::other("no input"));
    }
    let decoders = match tiers[..] {
        [""] => default_decoder().to_string(),
        _ => tiers.join(", "),
    };
    // The CPU that a new thread runs on, where races will run.
    let core = std::thread::Builder::new()
        .spawn(|| pin(None))
        .ok()
        .and_then(|t| t.join().ok())
        .flatten();
    println!(
        "Tuning on {} of {}, in blocks of {} down to {}. Decoders: {decoders}{}.",
        human_size(data.len()),
        files.join(", "),
        bs_string(bs),
        bs_string(bs_min),
        core.map(|c| format!(", timed on CPU {c}"))
            .unwrap_or_default()
    );
    let mut t = Tuner {
        data,
        bs_max: bs,
        bs_min,
        cpus: f.cpu as usize,
        tiers,
        samples: 3,
        least: f.time,
        min_gain: f.min / 100.0,
        max_size: f.max / 100.0,
        verbose: f.verbose,
        all: f.all,
        beam: f.beam as usize,
        passes: f.passes as usize,
        quiet: f.quiet,
        start: Instant::now(),
        shown: AtomicUsize::new(0),
        core,
        cpu_off,
        stopped: Arc::new(AtomicBool::new(false)),
        told: AtomicBool::new(false),
        names,
        tried: HashMap::new(),
    };
    // Enter stops the search, as Go's first Ctrl-C does: std has no signals to catch, and Ctrl-C
    // still exits. Only from a terminal, where a line is a key press.
    let stopped = Arc::clone(&t.stopped);
    let key = io::stdin().is_terminal()
        && std::thread::Builder::new()
            .spawn(move || {
                if io::stdin()
                    .read_line(&mut String::new())
                    .is_ok_and(|n| n > 0)
                {
                    stopped.store(true, Ordering::Relaxed);
                }
            })
            .is_ok();
    const IDLE: &str =
        "Keep the machine otherwise idle until tuning is done: other work skews the timings.";
    match key {
        true => t.say(&format!(
            "{IDLE}\nEnter stops the search and prints the table of the steps taken so far.\n"
        )),
        false => t.say(&format!("{IDLE}\n")),
    }
    let levels: Vec<Level> = t.names.iter().map(|n| n.0).collect();
    let (rows, base) = t.tune(&levels)?;
    // The example compresses the first input, as mz c takes one.
    t.print(&rows, &base, &inputs[0]);
    Ok(())
}

/// The name of the decoder this CPU uses.
fn default_decoder() -> &'static str {
    match () {
        _ if cpu::has(cpu::AVX512) => "AVX-512",
        _ if cpu::has(cpu::AVX2) => "AVX2",
        _ if cpu::has(cpu::NEON) => "NEON",
        _ if cpu::has(cpu::WASM_SIMD) => "SIMD128",
        _ => "generic",
    }
}

/// Pins the calling thread to CPU cpu, or with None to the one it runs on, and returns that CPU,
/// or None if the system doesn't let it.
#[cfg(windows)]
fn pin(cpu: Option<usize>) -> Option<usize> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetCurrentProcessorNumber() -> u32;
        fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
    }
    // SAFETY: the calls take and return plain values, and the handle of GetCurrentThread needs
    // no closing.
    let cpu = cpu.unwrap_or_else(|| unsafe { GetCurrentProcessorNumber() } as usize);
    let mask = 1usize.checked_shl(u32::try_from(cpu).ok()?)?;
    (unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) } != 0).then_some(cpu)
}

/// Pins the calling thread to CPU cpu, or with None to the one it runs on, and returns that CPU,
/// or None if the system doesn't let it.
#[cfg(target_os = "linux")]
fn pin(cpu: Option<usize>) -> Option<usize> {
    unsafe extern "C" {
        fn sched_getcpu() -> i32;
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }
    // SAFETY: sched_getcpu takes nothing; sched_setaffinity reads the size bytes of set, a
    // cpu_set_t of 1024 CPUs, for the calling thread (pid 0).
    let cpu = match cpu {
        Some(c) => c,
        None => usize::try_from(unsafe { sched_getcpu() }).ok()?,
    };
    let mut set = [0u64; 16];
    *set.get_mut(cpu / 64)? |= 1 << (cpu % 64);
    (unsafe { sched_setaffinity(0, size_of_val(&set), set.as_ptr()) } == 0).then_some(cpu)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn pin(_: Option<usize>) -> Option<usize> {
    None
}

/// An encoding of the sample: its level, options and block size, size, encode time and decode
/// speed in MB/s per tier (Go's `tunePoint`).
#[derive(Clone)]
struct Point {
    level: Level,
    steps: Steps,
    bs: usize,
    size: usize,
    enc: Duration,
    dec: Vec<f64>,
    blocks: Option<Blocks>,
    /// Hashes the blocks, which tells encodings apart without them.
    sum: u64,
    /// The decode speed gain over vs, which it was timed against.
    vs: Key,
    gain: f64,
}

impl Point {
    fn new(level: Level, steps: Steps, bs: usize) -> Point {
        Point {
            level,
            steps,
            bs,
            size: 0,
            enc: Duration::ZERO,
            dec: Vec::new(),
            blocks: None,
            sum: 0,
            vs: (Steps::default(), 0),
            gain: 0.0,
        }
    }

    fn key(&self) -> Key {
        (self.steps, self.bs)
    }

    /// The point without its blocks.
    fn bare(&self) -> Point {
        Point {
            blocks: None,
            ..self.clone()
        }
    }

    fn blocks(&self) -> Blocks {
        Arc::clone(self.blocks.as_ref().expect("point without its blocks"))
    }
}

/// Finds the options and block sizes that decode fastest for their size (Go's `tuner`).
struct Tuner {
    data: Vec<u8>,
    bs_max: usize,
    bs_min: usize,
    cpus: usize,
    /// The decoders to time: "" for the one this CPU uses, "avx512" or "avx2".
    tiers: Vec<&'static str>,
    samples: usize,
    least: Duration,
    min_gain: f64,
    max_size: f64,
    verbose: bool,
    all: bool,
    beam: usize,
    passes: usize,
    quiet: bool,
    start: Instant,
    /// The length of the status line on stderr.
    shown: AtomicUsize,
    /// The CPU that races run on, if the system lets them be pinned.
    core: Option<usize>,
    /// The `minlz::cpu` features turned off for the whole run.
    cpu_off: u32,
    /// Set by Enter, which stops the climbs, and whether that was told.
    stopped: Arc<AtomicBool>,
    told: AtomicBool,
    names: Vec<(Level, String)>,
    /// The points climb encoded at its level, without their blocks, and their decode speed
    /// once timed.
    tried: HashMap<Key, Point>,
}

/// A step a round of climb may take (Go's `step` in `climb`).
struct Step {
    p: Point,
    score: f64,
    /// The decode speed and size against `beam[from]`, which it was timed against unless it
    /// changes nothing.
    gain: f64,
    cost: f64,
    from: usize,
}

/// What climb keeps over its rounds, and of the round under way (the locals of Go's `climb`
/// that its closures share).
struct Climb {
    slots: Slots,
    /// The steps that qualified but not when timed again, until a step is taken.
    dropped: Vec<String>,
    steps: Vec<Step>,
    /// The step on that gained most.
    most: Option<Step>,
    over_max: bool,
    /// Of the slots to try, the one under way, and its number of all.
    n: usize,
    m: usize,
    slot: Option<usize>,
}

impl Climb {
    /// Keeps s, or the better score of a combination reached from two.
    fn add(&mut self, beam: usize, s: Step) {
        match self.steps.iter().position(|o| o.p.key() == s.p.key()) {
            None => self.steps.push(s),
            Some(i) if s.score > self.steps[i].score => self.steps[i] = s,
            Some(_) => return,
        }
        // Only the best `beam` go on, which need their blocks.
        self.steps.sort_by(|a, b| b.score.total_cmp(&a.score));
        for s in self.steps.iter_mut().skip(beam) {
            s.p.blocks = None;
        }
    }
}

/// Makes climb try less often what gained little: an option one step on (slot 2i) or off
/// (2i+1), and smaller (slot 2n) or larger blocks (2n+1), for n options. A slot misses if none of
/// its tries in a round qualifies, unless it is a step on that gains at least half of -min, which
/// may qualify at the next point. It then waits 1, then 2, then at most 4 rounds before it is
/// tried again, so surprises are still found (Go's `tuneSlots`).
struct Slots {
    wait: Vec<u32>,
    miss: Vec<u32>,
    /// Of the round: the best decode gain of the tries of each slot, NaN without tries, and
    /// whether one qualified.
    best: Vec<f64>,
    hit: Vec<bool>,
    /// Tries every slot: a round that finds no step tries again with all before the climb ends.
    all: bool,
}

impl Slots {
    fn new(n: usize) -> Slots {
        Slots {
            wait: vec![0; n],
            miss: vec![0; n],
            best: vec![f64::NAN; n],
            hit: vec![false; n],
            all: false,
        }
    }

    /// Reports whether slot k waits this round.
    fn skip(&self, k: usize) -> bool {
        !self.all && self.wait[k] > 0
    }

    /// Reports whether a slot waits this round.
    fn waiting(&self) -> bool {
        !self.all && self.wait.iter().any(|&w| w > 0)
    }

    /// Records a try of slot k: its decode gain, and whether it qualified.
    fn note(&mut self, k: usize, gain: f64, hit: bool) {
        if self.best[k].is_nan() || gain > self.best[k] {
            self.best[k] = gain;
        }
        self.hit[k] |= hit;
    }

    /// Applies the tries of the round, with min_gain as -min.
    fn end(&mut self, min_gain: f64) {
        for k in 0..self.wait.len() {
            if self.best[k].is_nan() {
                self.wait[k] = self.wait[k].saturating_sub(1);
            } else if self.hit[k] || k % 2 == 0 && self.best[k] >= min_gain / 2.0 {
                (self.wait[k], self.miss[k]) = (0, 0);
            } else {
                self.miss[k] += 1;
                self.wait[k] = 1 << (self.miss[k] - 1).min(2);
            }
            (self.best[k], self.hit[k]) = (f64::NAN, false);
        }
    }
}

/// Reports whether a step off makes the blocks smaller without slowing decoding by half of
/// min_gain, or a step on gains at least min_gain.
fn qualifies(min_gain: f64, down: bool, gain: f64, cost: f64) -> bool {
    match down {
        true => cost < 0.0 && gain > -min_gain / 2.0,
        false => gain >= min_gain,
    }
}

fn geomean(v: &[f64]) -> f64 {
    (v.iter().map(|x| x.ln()).sum::<f64>() / v.len() as f64).exp()
}

impl Tuner {
    fn name(&self, level: Level) -> &str {
        &self
            .names
            .iter()
            .find(|n| n.0 == level)
            .expect("a level tuned")
            .1
    }

    /// The options of a point, and its block size if smaller than -bs.
    fn label(&self, steps: Steps, bs: usize) -> String {
        match bs < self.bs_max {
            true => format!("-bs {} {steps}", bs_string(bs)),
            false => steps.to_string(),
        }
    }

    /// Climbs from each level without options and returns the points that no other beats on
    /// both size and decode speed, smallest first, and the smallest level without options that
    /// the table compares them with.
    fn tune(&mut self, levels: &[Level]) -> io::Result<(Vec<Point>, Point)> {
        // The levels without options are timed together, so the climbs, which time each step
        // against the last, compare.
        let mut bases = Vec::new();
        for &l in levels {
            self.status(&format!("level {}: encoding without options", self.name(l)));
            bases.push(self.encode(l, Steps::default(), self.bs_max)?);
        }
        // Options don't change stored blocks, which users should know.
        for b in &bases {
            let blocks = b.blocks();
            // A last block shorter than the others can be stored for its size alone.
            let mut full = blocks.len();
            if !self.data.len().is_multiple_of(self.bs_max) && full > 1 {
                full -= 1;
            }
            let stored = blocks[..full]
                .iter()
                .filter(|b| b.len() > 1 && b[0] == 0 && b[1] == 0)
                .count();
            self.say("");
            let name = self.name(b.level);
            if stored == full {
                println!(
                    "Level {name}: the input doesn't compress, so the options have no effect on it."
                );
            } else if stored > 0 {
                println!(
                    "Level {name}: {stored} of {full} blocks don't compress and are stored as they are: the options have no effect on them."
                );
            }
        }
        self.status("timing without options");
        let sets: Vec<Blocks> = bases.iter().map(Point::blocks).collect();
        let sets: Vec<&[Vec<u8>]> = sets.iter().map(|s| &s[..]).collect();
        for (b, d) in bases.iter_mut().zip(self.race(&sets)?) {
            b.dec = d;
        }
        // The table compares with the smallest level without options, which keeps its blocks
        // for that.
        let r = (0..bases.len())
            .min_by_key(|&i| bases[i].size)
            .expect("a level");
        let mut all = Vec::new();
        for (i, b) in bases.iter_mut().enumerate() {
            all.extend(self.climb(b.clone())?);
            if i != r {
                b.blocks = None;
            }
        }
        let rows = self.pick(self.frontier(all));
        self.finish(bases.swap_remove(r), rows)
    }

    /// Returns the points of all that no other beats on both size and decode speed, smallest
    /// first. A point that is no smaller must decode more than half of min_gain faster than the
    /// one before, so that options that time faster by noise don't take its place. Points of the
    /// same blocks are the same: the first has the fewest options and steps.
    fn frontier(&self, mut all: Vec<Point>) -> Vec<Point> {
        // By size, then with fewer options, smaller steps and larger blocks: an option that
        // changes nothing loses to the point without it, and minmatch=3 that makes the blocks of
        // lits to lits.
        all.sort_by(|a, b| {
            let (an, asum) = a.steps.count();
            let (bn, bsum) = b.steps.count();
            (a.size, an, asum, b.bs).cmp(&(b.size, bn, bsum, a.bs))
        });
        let margin = if self.all { 0.0 } else { self.min_gain / 2.0 };
        let mut front: Vec<Point> = Vec::new();
        // Of the same blocks only the first counts, also when others came between.
        let mut seen = HashSet::new();
        for p in all {
            if !seen.insert(p.sum) {
                continue;
            }
            match front.last() {
                Some(l) if geomean(&p.dec) <= geomean(&l.dec) * (1.0 + margin) => {}
                Some(l) if p.size == l.size => *front.last_mut().unwrap() = p,
                _ => front.push(p),
            }
        }
        front
    }

    /// Returns the points of front to print: all with -all, else the first and the fastest
    /// within each size cost over it of 0.25, 0.5, 1, 2, 4, 8, 16 and 32%, and -max. front is
    /// sorted by size and by decode speed.
    fn pick(&self, front: Vec<Point>) -> Vec<Point> {
        if self.all {
            return front;
        }
        let (mut rows, mut last) = (vec![0], 0);
        for c in [
            0.0025,
            0.005,
            0.01,
            0.02,
            0.04,
            0.08,
            0.16,
            0.32,
            self.max_size,
        ] {
            let limit = front[0].size as f64 * (1.0 + c.min(self.max_size));
            let mut i = last;
            while i + 1 < front.len() && front[i + 1].size as f64 <= limit {
                i += 1;
            }
            if i > last {
                rows.push(i);
                last = i;
            }
        }
        rows.into_iter().map(|i| front[i].clone()).collect()
    }

    /// Encodes the rows again and times each against base, the encoding without options that
    /// the table compares them with, so their speeds don't depend on the chain of steps that
    /// found them. A row that then doesn't decode more than half of min_gain faster than the row
    /// before it is dropped. Returns the rows, and base with its speed.
    fn finish(&self, mut base: Point, mut rows: Vec<Point>) -> io::Result<(Vec<Point>, Point)> {
        let nt = self.tiers.len();
        let (mut best, mut ratio) = (vec![0.0; nt], Vec::new());
        let mut raced = false;
        let n = rows.len();
        for (i, row) in rows.iter_mut().enumerate() {
            self.status(&format!(
                "timing the table: {}/{n}, {}",
                i + 1,
                self.label(row.steps, row.bs)
            ));
            let c = self.encode_timed(row.level, row.steps, row.bs)?;
            row.enc = c.enc;
            // A row that is base is as fast as it, not as a timing of the two says.
            if c.level == base.level && c.key() == base.key() {
                ratio.push(vec![1.0; nt]);
                continue;
            }
            let d = self.race(&[&base.blocks()[..], &c.blocks()[..]])?;
            raced = true;
            ratio.push((0..nt).map(|j| d[1][j] / d[0][j]).collect());
            for (b, &d) in best.iter_mut().zip(&d[0]) {
                *b = d.max(*b);
            }
        }
        if !raced {
            best = self.race(&[&base.blocks()[..]])?.swap_remove(0);
        }
        base.dec = best.clone();
        let margin = if self.all { 0.0 } else { self.min_gain / 2.0 };
        let mut keep: Vec<Point> = Vec::new();
        for (mut p, r) in rows.into_iter().zip(ratio) {
            p.dec = best.iter().zip(r).map(|(b, r)| b * r).collect();
            if keep
                .last()
                .is_none_or(|l| geomean(&p.dec) > geomean(&l.dec) * (1.0 + margin))
            {
                keep.push(p);
            }
        }
        self.say("");
        Ok((keep, base))
    }

    /// Returns the points it steps to from base, from up to -beam combinations at a time. From
    /// each, it tries every option one step off and one step on, and half and twice the block
    /// size, timed against it. A step off or a larger block scores above all steps on if it makes
    /// the blocks smaller without slowing decoding by half of min_gain: options set earlier can
    /// stop paying once others are set. A step on or a smaller block scores its decode gain per
    /// size cost, if it gains at least min_gain. The best -beam steps of all are the next
    /// combinations. No combination is visited twice, so options don't go on and off in turns.
    /// A step that changes the blocks but doesn't qualify may hide one that does: one decoder
    /// may gain nothing from a length of 128 but from 64. So an option then tries its later
    /// steps, and turning it off, and the block size its smaller halves and -bs, the first that
    /// qualifies counting as the step.
    /// What gained little is tried less often for a while ([`Slots`]); a round that finds no step
    /// without it tries again with all, so the climb only ends when nothing qualifies. A try
    /// that qualifies, or nearly does, is timed again at once (-passes in all), as the best of
    /// many tries is likely to have been timed lucky.
    fn climb(&mut self, base: Point) -> io::Result<Vec<Point>> {
        let name = self.name(base.level).to_string();
        let nb = 2 * N;
        let limit = base.size as f64 * (1.0 + self.max_size);
        let over = |c: &Point| c.size as f64 > limit;
        let mut beam = vec![base.clone()];
        let mut path = vec![base.bare()];
        let mut visited = HashSet::from([base.key()]);
        // A combination reached again keeps the size and decode speed it was timed with, so it
        // isn't encoded or timed again.
        self.tried = HashMap::from([(base.key(), base.bare())]);
        // The options that change nothing at base: the level ignores them. Elsewhere, other
        // options can make an option change nothing (as storing every stream does shaping), so it
        // is checked again at each point.
        let mut ignored = [false; N];
        let mut cl = Climb {
            slots: Slots::new(nb + 2),
            dropped: Vec::new(),
            steps: Vec::new(),
            most: None,
            over_max: false,
            n: 0,
            m: 0,
            slot: None,
        };
        let mut round = 1;
        loop {
            if self.stopping() {
                return Ok(path);
            }
            (cl.most, cl.over_max, cl.n, cl.m) = (None, false, 0, 0);
            cl.steps.clear();
            let skipping = cl.slots.waiting();
            if skipping && self.verbose {
                let names: Vec<String> = (0..nb + 2)
                    .filter(|&k| cl.slots.skip(k))
                    .map(|k| match k.checked_sub(nb) {
                        Some(j) => ["smaller blocks", "larger blocks"][j].to_string(),
                        None => format!("{}{}", KEYS[k / 2].0, [" on", " off"][k % 2]),
                    })
                    .collect();
                self.say(&format!(
                    "level {name}, step {round}: tried less often: {}",
                    names.join(", ")
                ));
            }
            // The slots to try, of each point of the beam: a slot's tries, as its look-ahead,
            // count as one, so the total holds. It can end below it, as the tries of a slot may
            // all have been visited.
            for cur in &beam {
                for (i, k) in KEYS.iter().enumerate() {
                    cl.m += usize::from(cur.steps.0[i] > 0 && !cl.slots.skip(2 * i + 1));
                    cl.m += usize::from(
                        !ignored[i] && cur.steps.0[i] < k.1.max(1) && !cl.slots.skip(2 * i),
                    );
                }
                cl.m += usize::from(cur.bs < self.bs_max && !cl.slots.skip(nb + 1));
                cl.m += usize::from(cur.bs / 2 >= self.bs_min && !cl.slots.skip(nb));
            }
            for (bi, cur) in beam.iter().enumerate() {
                if self.stopping() {
                    return Ok(path);
                }
                cl.slot = None;
                // The block sizes: larger is a step off, twice then -bs; smaller a step on,
                // halving down to -bs.min.
                for (j, bs) in [cur.bs * 2, self.bs_max].into_iter().enumerate() {
                    if bs <= cur.bs
                        || bs > self.bs_max
                        || j > 0 && bs == cur.bs * 2
                        || visited.contains(&(cur.steps, bs))
                        || cl.slots.skip(nb + 1)
                    {
                        continue;
                    }
                    self.progress(&mut cl, &name, round, cur.steps, bs, nb + 1);
                    let c = self.point(cur.level, cur.steps, bs)?;
                    if self.try_step(&mut cl, &name, cur, bi, c, nb + 1)? {
                        break;
                    }
                }
                let mut bs = cur.bs / 2;
                while bs >= self.bs_min && !cl.slots.skip(nb) {
                    if !visited.contains(&(cur.steps, bs)) {
                        self.progress(&mut cl, &name, round, cur.steps, bs, nb);
                        let c = self.point(cur.level, cur.steps, bs)?;
                        if c.sum != cur.sum {
                            if over(&c) {
                                cl.over_max = true;
                                break;
                            }
                            if self.try_step(&mut cl, &name, cur, bi, c, nb)? {
                                break;
                            }
                        }
                    }
                    bs /= 2;
                }
                for (i, key) in KEYS.iter().enumerate() {
                    if self.stopping() {
                        return Ok(path);
                    }
                    // Steps off: one step, then off.
                    let downs = match cur.steps.0[i] {
                        _ if cl.slots.skip(2 * i + 1) => vec![],
                        0 => vec![],
                        1 => vec![0],
                        s => vec![s - 1, 0],
                    };
                    for d in downs {
                        let mut st = cur.steps;
                        st.0[i] = d;
                        if visited.contains(&(st, cur.bs)) {
                            continue;
                        }
                        self.progress(&mut cl, &name, round, st, cur.bs, 2 * i + 1);
                        let mut c = self.point(cur.level, st, cur.bs)?;
                        if c.sum == cur.sum {
                            // The option no longer changes anything: drop it.
                            c.dec = cur.dec.clone();
                            let s = Step {
                                p: c,
                                score: f64::INFINITY,
                                gain: 0.0,
                                cost: 0.0,
                                from: bi,
                            };
                            cl.add(self.beam, s);
                            cl.slots.note(2 * i + 1, 0.0, true);
                            break;
                        }
                        if self.try_step(&mut cl, &name, cur, bi, c, 2 * i + 1)? {
                            break;
                        }
                    }
                    if ignored[i] || cur.steps.0[i] >= key.1.max(1) || cl.slots.skip(2 * i) {
                        continue;
                    }
                    let mut st = cur.steps;
                    st.set(i, st.0[i] + 1);
                    self.progress(&mut cl, &name, round, st, cur.bs, 2 * i);
                    let Some(first) = self.next(cur, i, cur.steps.0[i])? else {
                        ignored[i] = ignored[i] || cur.key() == base.key();
                        continue;
                    };
                    // Steps on: the next that changes the blocks, then the later ones while none
                    // qualifies.
                    let mut c = Some(first);
                    while let Some(p) = c.take() {
                        if over(&p) {
                            cl.over_max = true;
                            break;
                        }
                        if !visited.contains(&p.key())
                            && self.try_step(&mut cl, &name, cur, bi, p.clone(), 2 * i)?
                        {
                            break;
                        }
                        let mut at = p.steps.0[i];
                        c = loop {
                            match self.next(cur, i, at)? {
                                Some(q) if q.sum == p.sum => at = q.steps.0[i],
                                q => break q,
                            }
                        };
                        if let Some(q) = &c {
                            self.progress(&mut cl, &name, round, q.steps, q.bs, 2 * i);
                        }
                    }
                }
            }
            cl.slots.end(self.min_gain);
            if cl.steps.is_empty() {
                if !skipping {
                    let mut why = format!("no step gains {}% decode speed", 100.0 * self.min_gain);
                    if !cl.dropped.is_empty() {
                        why = format!(
                            "the steps that qualified didn't when timed again: {}",
                            cl.dropped.join("; ")
                        );
                    } else if let Some(m) = &cl.most {
                        why += &format!(
                            ", the most was {} with {:+.1}% for {:+.2}% size",
                            self.label(m.p.steps, m.p.bs),
                            100.0 * m.gain,
                            100.0 * m.cost
                        );
                    }
                    if cl.over_max {
                        why += &format!(
                            "; steps past -max {}% size weren't tried",
                            100.0 * self.max_size
                        );
                    }
                    self.say(&format!("level {name}, step {round}: done: {why}"));
                    return Ok(path);
                }
                // What waited may hold a step: try again with all, which mostly were timed now.
                if self.verbose {
                    self.say(&format!("level {name}, step {round}: no step; trying all"));
                }
                cl.slots.all = true;
                continue;
            }
            cl.slots.all = false;
            cl.dropped.clear();
            beam.clear();
            for (i, s) in std::mem::take(&mut cl.steps)
                .into_iter()
                .take(self.beam)
                .enumerate()
            {
                visited.insert(s.p.key());
                // Letters name the combinations of a round in the order of the beam, which
                // s.from indexes.
                let mut step = round.to_string();
                if self.beam > 1 {
                    step += &tune_path(i);
                    if round > 1 && s.from != i {
                        step += &format!(" (from {}{})", round - 1, tune_path(s.from));
                    }
                }
                self.say(&format!(
                    "level {name}, step {step}: {}, size {:+.2}%, decode {:+.1}% ({:+.2}%, {:+.1}% this step)",
                    self.label(s.p.steps, s.p.bs),
                    100.0 * (s.p.size as f64 / base.size as f64 - 1.0),
                    100.0 * (geomean(&s.p.dec) / geomean(&base.dec) - 1.0),
                    100.0 * s.cost,
                    100.0 * s.gain
                ));
                let mut p = s.p;
                // The next round times against its blocks, which a point from tried doesn't have.
                if p.blocks.is_none() {
                    p.blocks = self.encode(p.level, p.steps, p.bs)?.blocks;
                }
                path.push(p.bare());
                beam.push(p);
            }
            round += 1;
        }
    }

    /// Reports whether Enter stopped the search, which it tells once: the climbs stop when the
    /// timing under way is done, which can take a second.
    fn stopping(&self) -> bool {
        let stopped = self.stopped.load(Ordering::Relaxed);
        if stopped && !self.told.swap(true, Ordering::Relaxed) {
            self.say("Stopped: the table follows with the steps taken so far.");
        }
        stopped
    }

    /// Counts the slot k when it is new, and shows the try.
    fn progress(&self, cl: &mut Climb, name: &str, round: usize, st: Steps, bs: usize, k: usize) {
        if cl.slot != Some(k) {
            (cl.slot, cl.n) = (Some(k), cl.n + 1);
        }
        self.status(&format!(
            "level {name}, step {round}: {}/{}, {}",
            cl.n,
            cl.m,
            self.label(st, bs)
        ));
    }

    /// Times c against cur, unless it was timed before, and keeps it if it qualifies, which it
    /// reports to slot k and returns. Odd slots are steps off.
    fn try_step(
        &mut self,
        cl: &mut Climb,
        name: &str,
        cur: &Point,
        from: usize,
        mut c: Point,
        k: usize,
    ) -> io::Result<bool> {
        let down = k % 2 == 1;
        let cost = c.size as f64 / cur.size as f64 - 1.0;
        let (passes, min_gain) = (self.passes, self.min_gain);
        let (note, gain);
        if c.dec.is_empty() {
            let near = |g: f64| passes > 1 && qualifies(min_gain, down, g + min_gain / 2.0, cost);
            let first;
            (c, first, gain) = self.timed(cur, c, &near)?;
            note = match near(first) {
                true => {
                    if qualifies(min_gain, down, first, cost)
                        && !qualifies(min_gain, down, gain, cost)
                    {
                        cl.dropped.push(format!(
                            "{} decode {:+.1}%, timed again {:+.1}%",
                            self.label(c.steps, c.bs),
                            100.0 * first,
                            100.0 * gain
                        ));
                    }
                    format!(" (first {:+.1}%, timed again)", 100.0 * first)
                }
                false => String::new(),
            };
        } else {
            // Timed before: against cur, in a round tried again with all, the gain is the one
            // timed then. Against another point, it is of the speeds timed then.
            note = " (timed before)".to_string();
            gain = match c.vs == cur.key() {
                true => c.gain,
                false => geomean(&c.dec) / geomean(&cur.dec) - 1.0,
            };
        }
        if self.verbose {
            self.say(&format!(
                "level {name} {:<44} size {:+6.2}% decode {:+6.1}%{note}",
                self.label(c.steps, c.bs),
                100.0 * cost,
                100.0 * gain
            ));
        }
        let ok = qualifies(min_gain, down, gain, cost);
        if !down && cl.most.as_ref().is_none_or(|m| gain > m.gain) {
            let p = c.bare();
            cl.most = Some(Step {
                p,
                score: 0.0,
                gain,
                cost,
                from,
            });
        }
        if ok {
            let score = match down {
                true => 1e6 - cost,
                false => gain / cost.max(1e-4),
            };
            let s = Step {
                p: c,
                score,
                gain,
                cost,
                from,
            };
            cl.add(self.beam, s);
        }
        cl.slots.note(k, gain, ok);
        Ok(ok)
    }

    /// Returns c with its decode speed timed against cur, which tried keeps, and its gain over
    /// cur in the first pass and in all. If again holds for the first gain, the two are timed in
    /// -passes passes while both are encoded, each keeping its best speed: other work only slows
    /// a timing, and a lucky gain most often had cur slowed.
    /// The speed is the one timed, not cur's times the gain: steps are picked for their gains,
    /// and the luck in each would add up over the steps.
    fn timed(
        &mut self,
        cur: &Point,
        mut c: Point,
        again: &impl Fn(f64) -> bool,
    ) -> io::Result<(Point, f64, f64)> {
        if c.blocks.is_none() {
            c.blocks = self.encode(c.level, c.steps, c.bs)?.blocks;
        }
        let sets = [cur.blocks(), c.blocks()];
        let mut d = self.race(&[&sets[0][..], &sets[1][..]])?;
        let first = geomean(&d[1]) / geomean(&d[0]) - 1.0;
        for p in 1..self.passes {
            // Enter ends the passes, keeping those done.
            if !again(first) || self.stopping() {
                break;
            }
            // Every other pass times c first, so in two passes each is timed first as often.
            let k = p % 2;
            let e = self.race(&[&sets[k][..], &sets[1 - k][..]])?;
            for (i, di) in d.iter_mut().enumerate() {
                for (x, &y) in di.iter_mut().zip(&e[i ^ k]) {
                    *x = x.max(y);
                }
            }
        }
        c.gain = geomean(&d[1]) / geomean(&d[0]) - 1.0;
        c.dec = d.swap_remove(1);
        c.vs = cur.key();
        self.tried.insert(c.key(), c.bare());
        let gain = c.gain;
        Ok((c, first, gain))
    }

    /// Returns cur with option i one step past from, or further while that changes no block of
    /// cur, or None if no step does.
    fn next(&mut self, cur: &Point, i: usize, from: u8) -> io::Result<Option<Point>> {
        let mut st = cur.steps;
        st.0[i] = from;
        while st.0[i] < KEYS[i].1.max(1) {
            st.set(i, st.0[i] + 1);
            let c = self.point(cur.level, st, cur.bs)?;
            if c.sum != cur.sum {
                return Ok(Some(c));
            }
        }
        Ok(None)
    }

    /// Returns the encoding of [`Tuner::encode`], or the point climb kept of it, without blocks.
    fn point(&mut self, level: Level, st: Steps, bs: usize) -> io::Result<Point> {
        if let Some(p) = self.tried.get(&(st, bs)) {
            return Ok(p.clone());
        }
        let p = self.encode(level, st, bs)?;
        self.tried.insert(p.key(), p.bare());
        Ok(p)
    }

    /// Runs f on up to -cpu threads, one per job at most, or on this thread with one, as
    /// wasm32-wasip1, which has no threads, runs it.
    fn on_threads<T: Send>(&self, jobs: usize, f: &(impl Fn(usize) -> T + Sync)) -> Vec<T> {
        let n = self.cpus.min(jobs);
        if n <= 1 {
            return vec![f(0)];
        }
        std::thread::scope(|s| {
            let threads: Vec<_> = (0..n)
                .map(|i| std::thread::Builder::new().spawn_scoped(s, move || f(i)))
                .collect();
            let join = |(i, t)| match t {
                Ok(t) => std::thread::ScopedJoinHandle::join(t)
                    .unwrap_or_else(|e| std::panic::resume_unwind(e)),
                // wasm32-wasip1 has no threads.
                Err(_) => f(i),
            };
            threads.into_iter().enumerate().map(join).collect()
        })
    }

    /// Encodes the sample in blocks of bs at level with the options of st, on -cpu threads. Its
    /// time is that of the threads together: with few blocks, the slowest would set the time of
    /// all, and their number the speed.
    fn encode(&self, level: Level, st: Steps, bs: usize) -> io::Result<Point> {
        let src: Vec<&[u8]> = self.data.chunks(bs).collect();
        let (opts, next) = (st.opts(), AtomicUsize::new(0));
        // The blocks a thread encoded, by their index, and its time.
        type Done = (Vec<(usize, Vec<u8>)>, Duration);
        let work = |_| -> io::Result<Done> {
            // Per thread, not per block: the timer steps 0.5 ms on Windows.
            let t0 = Instant::now();
            let mut dst = Vec::with_capacity(minlz::max_encoded_len(bs).unwrap_or(0));
            let mut out = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(b) = src.get(i) else { break };
                minlz::encode_opt(&mut dst, b, level, &opts)?;
                out.push((i, dst.clone()));
            }
            Ok((out, t0.elapsed()))
        };
        let mut p = Point::new(level, st, bs);
        let mut blocks = vec![Vec::new(); src.len()];
        for r in self.on_threads(src.len(), &work) {
            let (out, d) = r?;
            p.enc += d;
            for (i, b) in out {
                blocks[i] = b;
            }
        }
        let mut h = minlz::xxh3::Hasher::new();
        for b in &blocks {
            p.size += b.len();
            h.write(&(b.len() as u64).to_le_bytes());
            h.write(b);
        }
        p.sum = h.sum64();
        p.blocks = Some(Arc::new(blocks));
        Ok(p)
    }

    /// Returns [`Tuner::encode`] of the arguments. If that takes less than -time, its time is
    /// that of encodes it then repeats for at least -time, as a small input encodes in less than
    /// the timer tells apart. Those encode into a buffer per thread and keep nothing: to
    /// allocate one for each would time the page faults of new memory.
    fn encode_timed(&self, level: Level, st: Steps, bs: usize) -> io::Result<Point> {
        let start = Instant::now();
        let mut p = self.encode(level, st, bs)?;
        if start.elapsed() >= self.least {
            return Ok(p);
        }
        let src: Vec<&[u8]> = self.data.chunks(bs).collect();
        let opts = st.opts();
        let dsts: Vec<Mutex<Vec<u8>>> = (0..self.cpus.min(src.len()))
            .map(|_| Mutex::new(Vec::with_capacity(minlz::max_encoded_len(bs).unwrap_or(0))))
            .collect();
        let (mut busy, mut n, start) = (Duration::ZERO, 0, Instant::now());
        while n == 0 || start.elapsed() < self.least {
            let next = AtomicUsize::new(0);
            let work = |t: usize| -> io::Result<Duration> {
                let mut dst = dsts[t].lock().unwrap_or_else(|e| e.into_inner());
                let t0 = Instant::now();
                while let Some(b) = src.get(next.fetch_add(1, Ordering::Relaxed)) {
                    minlz::encode_opt(&mut dst, b, level, &opts)?;
                }
                Ok(t0.elapsed())
            };
            for d in self.on_threads(src.len(), &work) {
                busy += d?;
            }
            n += 1;
        }
        p.enc = busy / n;
        Ok(p)
    }

    /// Returns the decode speed in MB/s of each set of blocks with each tier. Each tier runs on
    /// a new thread, as a thread's cached decoder keeps the Huffman tier it started with, pinned
    /// to the CPU of `core` where the system allows: a thread that moves to another CPU, or a
    /// race on another than the races it is compared with, times another speed.
    fn race(&self, sets: &[&[Vec<u8>]]) -> io::Result<Vec<Vec<f64>>> {
        let mut res = vec![Vec::new(); sets.len()];
        for &tier in &self.tiers {
            if tier == "avx2" {
                cpu::disable(cpu::AVX512 | cpu::PIVCO_AVX512 | cpu::PIVCO_HIST_AVX512);
            }
            let pinned = || {
                if let Some(core) = self.core {
                    pin(Some(core));
                }
                self.race_tier(sets)
            };
            let best = std::thread::scope(|s| {
                match std::thread::Builder::new().spawn_scoped(s, pinned) {
                    Ok(t) => t.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
                    // wasm32-wasip1 has no threads.
                    Err(_) => self.race_tier(sets),
                }
            });
            cpu::enable_all();
            cpu::disable(self.cpu_off);
            for (r, v) in res.iter_mut().zip(best?) {
                r.push(v);
            }
        }
        Ok(res)
    }

    /// The decode speed in MB/s of each set of blocks: the best of -samples samples of at least
    /// -time, the sets in turn, every other round in reverse order.
    fn race_tier(&self, sets: &[&[Vec<u8>]]) -> io::Result<Vec<f64>> {
        let mut dst = Vec::with_capacity(self.bs_max);
        let mut best = vec![0.0f64; sets.len()];
        for s in 0..self.samples {
            for i in 0..sets.len() {
                let k = if s & 1 == 1 { sets.len() - 1 - i } else { i };
                // Whole passes until the sample is long enough, so no sample reads as zero on a
                // coarse timer.
                let (mut n, t0, mut d) = (0u32, Instant::now(), Duration::ZERO);
                while d < self.least {
                    for b in sets[k] {
                        minlz::decode(&mut dst, b)?;
                    }
                    n += 1;
                    d = t0.elapsed();
                }
                let mbps = f64::from(n) * self.data.len() as f64 / d.as_secs_f64() / 1e6;
                best[k] = best[k].max(mbps);
            }
        }
        Ok(best)
    }

    /// Replaces the status line on stderr: the time so far and msg.
    fn status(&self, msg: &str) {
        if self.quiet {
            return;
        }
        let secs = self.start.elapsed().as_secs_f64().round() as u64;
        let s = format!("[{}] {msg}", go_duration(Duration::from_secs(secs)));
        let shown = self.shown.swap(s.chars().count(), Ordering::Relaxed);
        eprint!("\r{s:<shown$}");
    }

    /// Clears the status line and prints msg on stderr, unless it is empty.
    fn say(&self, msg: &str) {
        if self.quiet {
            return;
        }
        let shown = self.shown.swap(0, Ordering::Relaxed);
        eprint!("\r{:shown$}\r", "");
        if !msg.is_empty() {
            eprintln!("{msg}");
        }
    }

    /// Prints the points, against base, and how to compress input with one of them.
    fn print(&self, front: &[Point], base: &Point, input: &str) {
        let mut s = format!("\n{:<6} {:>8} {:>8}", "level", "size", "+size");
        for tier in &self.tiers {
            s += &format!(" {:>15}", format!("decode {tier}").trim());
        }
        s += &format!(
            " {:>8} {:>11} {:>4}  -enc.opts\n",
            "+decode", "encode", "-bs"
        );
        let len = self.data.len() as f64;
        for p in front {
            s += &format!(
                "{:<6} {:7.2}% {:+7.2}%",
                self.name(p.level),
                100.0 * p.size as f64 / len,
                100.0 * (p.size as f64 / base.size as f64 - 1.0)
            );
            for d in &p.dec {
                s += &format!(" {d:10.0} MB/s");
            }
            let enc = match p.enc.is_zero() {
                true => "     -     ".to_string(),
                false => format!("{:6.0} MB/s", len / p.enc.as_secs_f64() / 1e6),
            };
            s += &format!(
                " {:+7.1}% {enc} {:>4}  {}\n",
                100.0 * (geomean(&p.dec) / geomean(&base.dec) - 1.0),
                bs_string(p.bs),
                p.steps
            );
        }
        // The third row usually carries options, without costing much size.
        s += &format!(
            "\nTo use a row, copy its last column into mz c, leaving -enc.opts out for (none), for example:\n$ {}\n",
            tune_command(&front[front.len().min(3) - 1], input)
        );
        print!("{s}");
    }
}

/// The letters of the i-th combination of a round: a to z, then aa.
fn tune_path(i: usize) -> String {
    let c = char::from(b'a' + (i % 26) as u8);
    match i {
        0..26 => c.to_string(),
        _ => format!("{}{c}", tune_path(i / 26 - 1)),
    }
}

/// The block size bs as -bs takes it.
fn bs_string(bs: usize) -> String {
    match bs {
        _ if bs.is_multiple_of(1 << 20) => format!("{}M", bs >> 20),
        _ if bs.is_multiple_of(1 << 10) => format!("{}K", bs >> 10),
        _ => bs.to_string(),
    }
}

/// Go's `humanSize`.
fn human_size(b: usize) -> String {
    const K: f64 = 1024.0;
    match b as f64 {
        v if v < K => format!("{b} B"),
        v if v < K * K => format!("{:.2} KiB", v / K),
        v if v < K * K * K => format!("{:.2} MiB", v / K / K),
        v => format!("{:.2} GiB", v / K / K / K),
    }
}

/// The mz c command that compresses input as p does, as a shell takes it.
fn tune_command(p: &Point, input: &str) -> String {
    // Not the level as given: it can be an alias that mz c doesn't take.
    let level = match p.level {
        Level::SuperFastSimd => "xfast",
        Level::FastestSimd => "1",
        Level::BalancedSimd => "2",
        Level::SmallestSimd => "3",
        _ => "ultra",
    };
    let mut cmd = vec![
        "mz".to_string(),
        "c".into(),
        format!("-{level}"),
        format!("-bs={}", bs_string(p.bs)),
    ];
    if p.steps != Steps::default() {
        cmd.push(format!("-enc.opts={}", p.steps));
    }
    // Options end at the input, unless it reads as one. tune opens "-" as a file, which mz c
    // takes as stdin.
    if input != "-" && input.starts_with('-') {
        cmd.push("--".into());
    }
    cmd.push(shell_arg(if input == "-" { "./-" } else { input }));
    cmd.join(" ")
}

/// s as a shell takes it literally: as it is if no shell treats its characters specially, else
/// in single quotes, or in double quotes on Windows, whose shells don't take single quotes.
fn shell_arg(s: &str) -> String {
    let plain =
        |c: char| c.is_ascii_alphanumeric() || "-_./:+,@".contains(c) || cfg!(windows) && c == '\\';
    match () {
        _ if !s.is_empty() && s.chars().all(plain) => s.to_string(),
        _ if cfg!(windows) => format!("\"{s}\""),
        _ => format!("'{}'", s.replace('\'', r"'\''")),
    }
}

/// The files of args, with wildcards expanded as Go's `filepathx.Glob` does: `*`, `?` and
/// `[...]` within a path element, and `**` for any number of directories.
fn expand_files(args: &[String]) -> io::Result<Vec<String>> {
    let mut files = Vec::new();
    for p in args {
        let Some(wild) = p.find(['*', '?', '[']).filter(|_| p != "-") else {
            files.push(p.clone());
            continue;
        };
        let dir = p[..wild].rfind(is_sep).map_or(0, |i| i + 1);
        let elems: Vec<&str> = p[dir..].split(is_sep).collect();
        let n = files.len();
        glob(&p[..dir], &elems, &mut HashSet::new(), &mut files)?;
        if files.len() == n {
            return Err(io::Error::other(format!("no files matched {p}")));
        }
    }
    Ok(files)
}

fn is_sep(c: char) -> bool {
    c == '/' || cfg!(windows) && c == '\\'
}

/// Appends to out the paths under dir, empty or ending in a separator, that match elems. A
/// directory it can't read is an error, as in Go's `**`: tuning on part of the input would
/// mislead.
fn glob(
    dir: &str,
    elems: &[&str],
    entered: &mut HashSet<(String, usize)>,
    out: &mut Vec<String>,
) -> io::Result<()> {
    let Some((&e, rest)) = elems.split_first() else {
        return Ok(());
    };
    // ** can come to a directory more than one way, as in a/**/**/f. Once lists each file once,
    // as Go's filepathx does.
    if !entered.insert((dir.to_string(), elems.len())) {
        return Ok(());
    }
    let path = if dir.is_empty() { "." } else { dir };
    let err = |e: io::Error| io::Error::new(e.kind(), format!("{path}: {e}"));
    let mut names = Vec::new();
    for d in std::fs::read_dir(path).map_err(err)? {
        let d = d.map_err(err)?;
        let t = d.file_type().map_err(err)?;
        names.push((d.file_name().to_string_lossy().into_owned(), t));
    }
    names.sort_by(|a, b| a.0.cmp(&b.0));
    if e == "**" {
        glob(dir, rest, entered, out)?;
        // Not into links, as Go's filepath.Walk: a link to a directory above would never end.
        for (name, _) in names.iter().filter(|n| n.1.is_dir()) {
            glob(&format!("{dir}{name}/"), elems, entered, out)?;
        }
        return Ok(());
    }
    for (name, t) in names {
        if !matches(e, &name) {
            continue;
        }
        let p = format!("{dir}{name}");
        if rest.is_empty() {
            out.push(p);
            continue;
        }
        // A link to nothing is no directory, but one it can't follow is as a directory it can't
        // read.
        let is_dir = t.is_dir()
            || t.is_symlink()
                && match std::fs::metadata(&p) {
                    Ok(m) => m.is_dir(),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => false,
                    Err(e) => return Err(io::Error::new(e.kind(), format!("{p}: {e}"))),
                };
        if is_dir {
            glob(&format!("{p}/"), rest, entered, out)?;
        }
    }
    Ok(())
}

/// Reports whether name matches pattern as Go's `filepath.Match` matches a path element: `*`
/// any characters, `?` one, `[...]` one of a class of characters and ranges, which `^` negates.
/// `\` quotes the next character, but on Windows, where it is a separator.
fn matches(pattern: &str, name: &str) -> bool {
    fn quoted(p: &[char], i: &mut usize) -> Option<char> {
        if p.get(*i) == Some(&'\\') && !cfg!(windows) {
            *i += 1;
        }
        let c = p.get(*i).copied();
        *i += 1;
        c
    }
    // Where the token of p at i ends, if it matches c.
    fn one(p: &[char], mut i: usize, c: char) -> Option<usize> {
        match *p.get(i)? {
            '?' => Some(i + 1),
            '[' => {
                i += 1;
                let neg = p.get(i) == Some(&'^');
                i += usize::from(neg);
                let (start, mut hit) = (i, false);
                while p.get(i)? != &']' || i == start {
                    let lo = quoted(p, &mut i)?;
                    let hi = match p.get(i) {
                        Some('-') if p.get(i + 1) != Some(&']') => {
                            i += 1;
                            quoted(p, &mut i)?
                        }
                        _ => lo,
                    };
                    hit |= lo <= c && c <= hi;
                }
                (hit != neg).then_some(i + 1)
            }
            _ => (quoted(p, &mut i)? == c).then_some(i),
        }
    }
    let (p, n): (Vec<char>, Vec<char>) = (pattern.chars().collect(), name.chars().collect());
    // On a mismatch only the last * takes one more character. Every other token takes one, so
    // the earlier stars can't do better, and retrying them all is exponential in the stars.
    let (mut pi, mut ni, mut star) = (0, 0, None);
    loop {
        if p.get(pi) == Some(&'*') {
            pi += 1;
            star = Some((pi, ni));
        } else if pi == p.len() && ni == n.len() {
            return true;
        } else if let Some(next) = n.get(ni).and_then(|&c| one(&p, pi, c)) {
            (pi, ni) = (next, ni + 1);
        } else if let Some((sp, sn)) = star.filter(|&(_, sn)| sn < n.len()) {
            (pi, ni, star) = (sp, sn + 1, Some((sp, sn + 1)));
        } else {
            return false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc_opts::parse_steps;

    fn tuner(min_gain: f64, max_size: f64, all: bool) -> Tuner {
        Tuner {
            data: Vec::new(),
            bs_max: 8 << 20,
            bs_min: 1 << 20,
            cpus: 1,
            tiers: vec![""],
            samples: 3,
            least: Duration::from_millis(1),
            min_gain,
            max_size,
            verbose: false,
            all,
            beam: 2,
            passes: 2,
            quiet: true,
            start: Instant::now(),
            shown: AtomicUsize::new(0),
            core: None,
            cpu_off: 0,
            stopped: Arc::new(AtomicBool::new(false)),
            told: AtomicBool::new(false),
            names: Vec::new(),
            tried: HashMap::new(),
        }
    }

    fn point(size: usize, dec: f64, sum: u64, steps: Steps) -> Point {
        let mut p = Point::new(Level::BalancedSimd, steps, 8 << 20);
        (p.size, p.dec, p.sum) = (size, vec![dec], sum);
        p
    }

    /// Go's `TestTuneSlots`: tries that gained little wait 1, 2, then at most 4 rounds, not after
    /// a step on that gains half of -min or a try that qualifies, and never in a round that tries
    /// all.
    #[test]
    fn slots_wait() {
        const MIN_GAIN: f64 = 0.02;
        let mut s = Slots::new(4);
        let waits = |s: &mut Slots, k: usize| {
            let mut n = 0;
            while s.skip(k) {
                s.end(MIN_GAIN);
                n += 1;
            }
            n
        };
        s.note(0, 0.001, false); // a step on that gains little
        s.note(1, 0.05, false); // a step off that doesn't qualify
        s.note(2, 0.015, false); // a step on that gains over half of -min
        s.end(MIN_GAIN);
        assert!(
            s.waiting() && !s.skip(2) && !s.skip(3),
            "waits {:?}",
            s.wait
        );
        s.all = true;
        assert!(!s.waiting() && !s.skip(0), "a round that tries all skips");
        s.all = false;
        for (i, want) in [1, 2, 4, 4].into_iter().enumerate() {
            if i > 0 {
                s.note(0, -0.01, false);
                s.end(MIN_GAIN);
            }
            assert_eq!(waits(&mut s, 0), want, "miss {}", i + 1);
        }
        s.note(0, 0.03, true);
        s.end(MIN_GAIN);
        assert!(
            !s.skip(0) && s.miss[0] == 0,
            "after a hit: {:?}",
            (s.wait[0], s.miss[0])
        );
    }

    /// A stopped search keeps the points so far, which before a step is the level alone.
    #[test]
    fn stopped_climb() {
        let mut t = tuner(0.02, 0.5, false);
        t.data = b"stop the climb ".repeat(1000);
        t.names = vec![(Level::BalancedSimd, "2".into())];
        t.stopped.store(true, Ordering::Relaxed);
        let base = t
            .encode(Level::BalancedSimd, Steps::default(), 8 << 20)
            .unwrap();
        let path = t.climb(base.clone()).unwrap();
        assert!(path.len() == 1 && path[0].key() == base.key() && t.told.load(Ordering::Relaxed));
    }

    /// Go's `TestTuneCommand`: levels as mz c takes them, and inputs as a shell takes them.
    #[test]
    fn command() {
        let st = parse_steps("split=1,shape").unwrap();
        let quote = |posix: &str, windows: &str| match cfg!(windows) {
            true => windows.to_string(),
            false => posix.to_string(),
        };
        let p = |level, bs, steps| Point::new(level, steps, bs);
        let none = Steps::default();
        for (p, input, want) in [
            (
                p(Level::BalancedSimd, 8 << 20, none),
                "silesia.tar",
                "mz c -2 -bs=8M silesia.tar".to_string(),
            ),
            (
                p(Level::SuperFastSimd, 64 << 10, st),
                "a",
                "mz c -xfast -bs=64K -enc.opts=split=1,shape a".into(),
            ),
            // tune opens "-" as a file, which mz c takes as stdin.
            (
                p(Level::UltraSimd, 1 << 20, none),
                "-",
                "mz c -ultra -bs=1M ./-".into(),
            ),
            // Options end at the input, unless it reads as one.
            (
                p(Level::FastestSimd, 1 << 20, none),
                "-x",
                "mz c -1 -bs=1M -- -x".into(),
            ),
            (
                p(Level::SmallestSimd, 1 << 20, none),
                "a b",
                format!("mz c -3 -bs=1M {}", quote("'a b'", r#""a b""#)),
            ),
        ] {
            assert_eq!(tune_command(&p, input), want, "{input:?}");
        }
        for (s, posix, windows) in [
            ("a$b", "'a$b'", r#""a$b""#),
            ("it's", r"'it'\''s'", r#""it's""#),
            (
                "dir/f-1.2_x+y,z@h:p",
                "dir/f-1.2_x+y,z@h:p",
                "dir/f-1.2_x+y,z@h:p",
            ),
            (r"C:\data\x", r"'C:\data\x'", r"C:\data\x"),
        ] {
            assert_eq!(shell_arg(s), quote(posix, windows), "{s:?}");
        }
    }

    /// Go's `TestTuneFrontier`: of the same blocks, the point with the fewest options, and a
    /// point that is no smaller only if it decodes more than half of -min faster, or any faster
    /// with -all.
    #[test]
    fn frontier() {
        let (mut one, mut two) = (Steps::default(), Steps::default());
        (one.0[0], two.0[0], two.0[1]) = (1, 1, 1);
        let none = Steps::default();
        let all = || {
            vec![
                point(100, 100.0, 1, none),
                point(100, 110.0, 1, one), // the same blocks with an option
                point(101, 100.5, 2, none), // faster by less than half of -min
                point(102, 103.0, 3, one), // faster by more
                point(102, 110.0, 4, two), // as small, and faster by more
                point(103, 110.2, 5, one), // faster by less
                point(104, 109.0, 6, none), // slower
            ]
        };
        for (all_flag, want) in [(false, vec![1, 4]), (true, vec![1, 2, 4, 5])] {
            let got: Vec<u64> = tuner(0.02, 0.5, all_flag)
                .frontier(all())
                .iter()
                .map(|p| p.sum)
                .collect();
            assert_eq!(got, want, "-all {all_flag}");
        }
        // Of the same blocks and as many options, the smallest steps: minmatch=3 that makes the
        // blocks of lits is lits.
        let lits = parse_steps("lits").unwrap();
        let mm3 = parse_steps("minmatch=3").unwrap();
        let f =
            tuner(0.02, 0.5, false).frontier(vec![point(1, 2.0, 9, mm3), point(1, 1.0, 9, lits)]);
        assert!(f.len() == 1 && f[0].steps == lits);
        // Of the same blocks also with other blocks between: the second of sum 1 doesn't take the
        // place of sum 2.
        let between = vec![
            point(1, 100.0, 1, none),
            point(1, 110.0, 2, one),
            point(1, 120.0, 1, two),
        ];
        let f = tuner(0.02, 0.5, false).frontier(between);
        assert!(f.len() == 1 && f[0].sum == 2);
    }

    /// Go's `TestTunePick`: the first row, and the largest within each size cost of 0.25 to 32%
    /// and -max. -all takes the whole frontier.
    #[test]
    fn pick() {
        let sizes = [
            10000, 10010, 10020, 10040, 10060, 10150, 11000, 13000, 16000,
        ];
        let front: Vec<Point> = sizes
            .iter()
            .map(|&s| point(s, 1.0, 0, Steps::default()))
            .collect();
        let got: Vec<usize> = tuner(0.02, 0.5, false)
            .pick(front.clone())
            .iter()
            .map(|p| p.size)
            .collect();
        assert_eq!(got, [10000, 10020, 10040, 10060, 10150, 11000, 13000]);
        assert_eq!(tuner(0.02, 0.5, true).pick(front).len(), sizes.len());
    }

    #[test]
    fn flags() {
        let args = |s: &[&str]| s.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let (f, inputs) = parse_flags(&args(&[
            "-v",
            "--time",
            "1ms",
            "-bs=64K",
            "-all=false",
            "-q=1",
            "x",
            "-y",
        ]))
        .unwrap();
        assert!(
            f.verbose && f.quiet && !f.all && f.bs == "64K" && f.time == Duration::from_millis(1)
        );
        assert_eq!(inputs, ["x", "-y"]);
        let (_, inputs) = parse_flags(&args(&["-level", "1", "--", "-x"])).unwrap();
        assert_eq!(inputs, ["-x"]);
        let (_, inputs) = parse_flags(&args(&["-", "x"])).unwrap();
        assert_eq!(inputs, ["-", "x"]);
        // As Go's flag package: ints in base 0, and an -h it doesn't define asks for help.
        let (f, _) = parse_flags(&args(&["-cpu", "0x2", "-beam=010", "-passes", "-3"])).unwrap();
        assert_eq!((f.cpu, f.beam, f.passes), (2, 8, -3));
        assert!(parse_flags(&args(&["-h=false"])).unwrap().0.help);
        assert!(!parse_flags(&args(&["-help=false"])).unwrap().0.help);
        for (argv, want) in [
            (&["-x", "a"][..], "flag provided but not defined: -x"),
            (&["-beam"], "flag needs an argument: -beam"),
            (
                &["-min", "two"],
                r#"invalid value "two" for flag -min: parse error"#,
            ),
            (
                &["-v=maybe"],
                r#"invalid boolean value "maybe" for -v: parse error"#,
            ),
            (
                &["-time", "5"],
                r#"invalid value "5" for flag -time: parse error"#,
            ),
            (
                &["-cpu", "0x-2"],
                r#"invalid value "0x-2" for flag -cpu: parse error"#,
            ),
            (&["---x"], "bad flag syntax: ---x"),
            (&["-=x"], "bad flag syntax: -=x"),
        ] {
            assert_eq!(
                parse_flags(&args(argv)).err().as_deref(),
                Some(want),
                "{argv:?}"
            );
        }
    }

    #[test]
    fn durations_as_go() {
        let ms = Duration::from_millis;
        for (s, want) in [
            ("125ms", Some(ms(125))),
            ("1m30s", Some(ms(90_000))),
            ("1.5s", Some(ms(1500))),
            (".5s", Some(ms(500))),
            ("2h", Some(Duration::from_secs(7200))),
            ("100us", Some(Duration::from_micros(100))),
            ("100µs", Some(Duration::from_micros(100))),
            ("0", Some(Duration::ZERO)),
            ("", None),
            ("5", None),
            ("1x", None),
            ("s", None),
            (".s", None),
            // -time refuses what isn't positive.
            ("-1s", Some(Duration::ZERO)),
            ("-", None),
            // Past Go's limit, about 292 years.
            ("2562048h", None),
            ("9999999999999999999999s", None),
        ] {
            assert_eq!(go_duration_value(s), want, "{s:?}");
        }
    }

    #[test]
    fn match_as_go() {
        for (p, n, want) in [
            ("*", "abc", true),
            ("*.txt", "a.txt", true),
            ("*.txt", "a.txt.gz", false),
            ("a?c", "abc", true),
            ("a?c", "ac", false),
            ("[a-c]x", "bx", true),
            ("[^a-c]x", "bx", false),
            ("[^a-c]x", "dx", true),
            ("[xy]", "y", true),
            ("[]", "]", false),
            ("a*b*c", "aXbYc", true),
            ("a*b*c", "aXbY", false),
            ("*ab", "aaab", true),
            ("", "", true),
        ] {
            assert_eq!(matches(p, n), want, "{p:?} {n:?}");
        }
        // Trying every split for each * would not finish.
        assert!(!matches(&("*a".repeat(20) + "b"), &"a".repeat(40)));
    }

    #[test]
    fn globs() {
        let dir = std::env::temp_dir().join(format!("mz-tune-glob-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub/deep")).unwrap();
        let files = ["a.txt", "b.txt", "c.log", "sub/d.txt", "sub/deep/e.txt"];
        for f in files {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let d = format!("{}/", dir.display());
        let got = |p: &str| {
            expand_files(&[format!("{d}{p}")]).map(|v| {
                v.iter()
                    .map(|f| f[d.len()..].to_string())
                    .collect::<Vec<_>>()
            })
        };
        assert_eq!(got("*.txt").unwrap(), ["a.txt", "b.txt"]);
        assert_eq!(
            got("**/*.txt").unwrap(),
            ["a.txt", "b.txt", "sub/d.txt", "sub/deep/e.txt"]
        );
        assert_eq!(
            got("**/**/*.txt").unwrap(),
            ["a.txt", "b.txt", "sub/d.txt", "sub/deep/e.txt"]
        );
        assert_eq!(got("s*/?.txt").unwrap(), ["sub/d.txt"]);
        assert!(got("*.none").is_err());
        assert_eq!(got("plain").unwrap(), ["plain"]);
        // ** doesn't follow a link to a directory, which here would loop.
        let up = dir.join("sub/up");
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&dir, &up);
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_dir(&dir, &up);
        #[cfg(not(any(unix, windows)))]
        let linked: io::Result<()> = Err(io::ErrorKind::Unsupported.into());
        match linked {
            Ok(()) => {
                let want = ["a.txt", "b.txt", "sub/d.txt", "sub/deep/e.txt"];
                assert_eq!(got("**/*.txt").unwrap(), want);
                assert_eq!(
                    got("sub/up/?.txt").unwrap(),
                    ["sub/up/a.txt", "sub/up/b.txt"]
                );
                #[cfg(windows)]
                std::fs::remove_dir(&up).unwrap();
                #[cfg(not(windows))]
                std::fs::remove_file(&up).unwrap();
            }
            Err(e) => eprintln!("link skipped: {e}"),
        }
        // A directory it can't read is an error, not a part of the input left out. Root reads it
        // anyway.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let deep = dir.join("sub/deep");
            std::fs::set_permissions(&deep, std::fs::Permissions::from_mode(0o000)).unwrap();
            let (res, root) = (got("**/*.txt"), std::fs::read_dir(&deep).is_ok());
            std::fs::set_permissions(&deep, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert!(root || res.is_err_and(|e| e.to_string().contains("deep")));
            // So is a link it can't follow, but a link to nothing is no directory.
            let (hide, gone, link) = (dir.join("hide"), dir.join("sub/gone"), dir.join("sub/in"));
            std::fs::create_dir_all(hide.join("deep")).unwrap();
            std::os::unix::fs::symlink(dir.join("none"), &gone).unwrap();
            std::os::unix::fs::symlink(hide.join("deep"), &link).unwrap();
            assert_eq!(got("sub/*/?.txt").unwrap(), ["sub/deep/e.txt"]);
            std::fs::set_permissions(&hide, std::fs::Permissions::from_mode(0o000)).unwrap();
            let (res, root) = (got("sub/*/?.txt"), std::fs::metadata(&link).is_ok());
            std::fs::set_permissions(&hide, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert!(root || res.is_err_and(|e| e.to_string().contains("sub/in")));
            for p in [&gone, &link] {
                std::fs::remove_file(p).unwrap();
            }
            for p in [hide.join("deep"), hide] {
                std::fs::remove_dir(p).unwrap();
            }
        }
        for f in files {
            std::fs::remove_file(dir.join(f)).unwrap();
        }
        for d in ["sub/deep", "sub", ""] {
            std::fs::remove_dir(dir.join(d)).unwrap();
        }
    }
}
