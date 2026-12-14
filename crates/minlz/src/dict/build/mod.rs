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

//! The dictionary builder, Go's `dict_build.go`.
//!
//! For each level, it selects the content from the samples with cover's `optimize`, which scores
//! each candidate by encoding the test samples at the level. In Go, it then starts a phrase book
//! for the content, from effort 2 encodes all the training input with both (pass 2), which numbers
//! the entries by their uses there and replaces content that it read rarely, trims the phrase book,
//! and at the SIMD levels adds dictionary tables. Each step is tested on the test samples, which
//! give no content, phrases or tables, but choose between options.
//!
//! Every step encodes as Go's builds without assembly do, so the builder builds Go's dictionaries.
//! The steps after the content need the encoders to report what they do (Go's `dictSink`): the
//! entries they copy, the copies and repeats with the bytes of the content they read, and the
//! streams of SIMD blocks. Until they do, the builder builds no phrase books or tables, and no
//! pass 2, so efforts 2 and 3 build as effort 1. Those steps take their places marked "Sink:".

use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use super::{Dict, ID_SIZE};
use crate::block::{self, Level, MAX_BLOCK_SIZE};
use crate::{Error, xxh3};

mod cover;
mod samples;
#[cfg(test)]
mod tests;

pub use samples::ReadAt;

/// The default content size.
const CONTENT: usize = 64 << 10;
/// The least content size.
const MIN_CONTENT: usize = 64;
/// The default memory.
const MEMORY: u64 = 256 << 20;
/// The most entries of a phrase book (`SPEC_DICT.md` 1.4).
const MAX_ENTRIES: usize = 65535;
/// The most dictionary tables of a stream of SIMD blocks.
const MAX_TABLES: usize = 4;
/// The efforts are 1 to this.
const MAX_EFFORT: usize = 3;

/// A dictionary that [`DictBuilder`] built for a level, and how it did on the test samples: the
/// samples kept apart to test the dictionaries. They give no content, phrases or tables, but choose
/// between options, such as which phrases to keep (see [`DictBuilder::build`]).
///
/// Equivalent to Go's `DictBuild`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DictBuild {
    /// The level the dictionary was built for.
    pub level: Level,
    /// The dictionary.
    pub dict: Dict,
    /// The size of the test samples compressed without a dictionary.
    pub without: u64,
    /// The size of the test samples compressed with the content alone.
    pub content: u64,
    /// The size of the test samples compressed with the content and the phrase book.
    pub phrases: u64,
    /// The size of the test samples compressed with the whole dictionary.
    pub size: u64,
    /// The bytes that the content takes in the dictionary.
    pub stored_content: usize,
    /// The bytes that the phrase book takes in the dictionary, with the size before it, or 0
    /// without one.
    pub stored_phrases: usize,
    /// The bytes that the dictionary tables take in the dictionary, with the size before them, or
    /// 0 without any.
    pub stored_tables: usize,
    /// The number of samples that the dictionary was built from, the same for each level.
    pub train_samples: usize,
    /// The number of test samples, the same for each level.
    pub test_samples: usize,
    /// The size of the samples that the dictionary was built from.
    pub train_bytes: u64,
    /// The size of the test samples.
    pub test_bytes: u64,
}

/// Builds dictionaries (`SPEC_DICT.md`) from samples of the data that they will compress, one for
/// each of several levels: with [`build`](Self::build) from samples in memory, and with
/// [`build_stream`](Self::build_stream) for the blocks of a stream.
///
/// The options are checked when a build starts. The same samples and options build the same
/// dictionaries as Go's builder of the same version, `BuildDicts` and `BuildStreamDicts`, whose
/// options these methods are.
///
/// # Example
///
/// ```
/// use minlz::Level;
/// use minlz::dict::DictBuilder;
///
/// // Records that the dictionary will compress one by one.
/// let records: Vec<String> = (0..400)
///     .map(|i| format!(r#"{{"id":{i},"user":"user{}","active":{}}}"#, i * 7 % 13, i % 3 == 0))
///     .collect();
/// let builds = DictBuilder::new(&[Level::Balanced])
///     .content_size(1 << 10)
///     .build(&records)
///     .unwrap();
/// let d = &builds[0].dict;
///
/// let mut block = Vec::new();
/// d.encode(&mut block, records[0].as_bytes(), Level::Balanced).unwrap();
/// let mut out = Vec::new();
/// d.decode(&mut out, &block).unwrap();
/// assert_eq!(out, records[0].as_bytes());
/// ```
#[derive(Clone, Debug)]
#[must_use]
pub struct DictBuilder {
    levels: Vec<Level>,
    content: usize,
    phrases: usize,
    phrase_share: f64,
    phrase_size: usize,
    phrases_any: bool,
    tables: usize,
    effort: usize,
    memory: u64,
    concurrency: usize,
}

impl DictBuilder {
    /// Returns a builder of a dictionary for each level of `levels`, at least one, each once, with
    /// the default options.
    pub fn new(levels: &[Level]) -> Self {
        DictBuilder {
            levels: levels.to_vec(),
            content: CONTENT,
            phrases: MAX_ENTRIES,
            phrase_share: 0.0,
            phrase_size: 0,
            phrases_any: false,
            tables: MAX_TABLES,
            effort: MAX_EFFORT,
            memory: MEMORY,
            concurrency: 0,
        }
    }

    /// Sets the most bytes of content of the dictionaries, from 64 to
    /// [`MAX_DICT_CONTENT_SIZE`](super::MAX_DICT_CONTENT_SIZE). The default is 64 KiB. Blocks of
    /// streams hold the block size minus the content.
    pub fn content_size(mut self, n: usize) -> Self {
        self.content = n;
        self
    }

    /// Sets the most entries of a phrase book, up to 65535, which is the default. 0 builds none.
    /// A phrase book holds strings of 4-64 bytes of the samples, which blocks copy by number.
    ///
    /// Phrase books are built for the levels that copy entries: every level but
    /// [`Level::SuperFast`]. Each keeps the entries that compress its test samples best: by default
    /// the entries used most, cut at one of a few numbers of uses, or none, whichever is smallest.
    /// [`Level::SuperFastSimd`], [`Level::Fastest`] and [`Level::Balanced`] and their SIMD levels
    /// take the fewest entries within 0.5% of that, as each entry costs them time, and none unless
    /// the entries save at least 3% ([`Level::SuperFastSimd`]), 1.5% ([`Level::Fastest`]), 0.8%
    /// ([`Level::FastestSimd`]) or 0.3% ([`Level::Balanced`] and [`Level::BalancedSimd`]) against
    /// the content alone. With [`phrase_min_share`](Self::phrase_min_share) or
    /// [`phrase_max_size`](Self::phrase_max_size), a level keeps the entries that they leave
    /// instead of a cut, or none, by the same rules.
    pub fn phrases(mut self, max: usize) -> Self {
        self.phrases = max;
        self
    }

    /// Leaves out the entries of phrase books that the test samples use less than `share` of all
    /// their entry uses: 0.001 leaves out those below 0.1%. Shares below 0.000001 can't be set.
    /// The default, 0, leaves out none. Smaller phrase books suit dictionaries that streams
    /// include. A level keeps no phrase book if the entries left don't save enough, as
    /// [`phrases`](Self::phrases) says.
    pub fn phrase_min_share(mut self, share: f64) -> Self {
        self.phrase_share = share;
        self
    }

    /// Keeps the entries of phrase books that the training samples use most for their size, that
    /// fit in `n` bytes of the dictionary. The default, 0, sets no limit. A level keeps no phrase
    /// book if those entries don't save enough, as [`phrases`](Self::phrases) says.
    pub fn phrase_max_size(mut self, n: usize) -> Self {
        self.phrase_size = n;
        self
    }

    /// Keeps phrase books usable at every level. By default, the phrase book of a level holds only
    /// the entries that the level finds, and [`Level::SuperFastSimd`], [`Level::Fastest`],
    /// [`Level::Balanced`] and their SIMD levels find fewer than [`Level::Smallest`] and
    /// [`Level::Ultra`]: none shorter than 6 bytes, 8 at [`Level::SuperFastSimd`], and one of those
    /// that start alike. With `on`, their phrase books also hold the entries that
    /// [`Level::Smallest`] uses, after their own, which makes them larger. The phrase limits apply
    /// to all entries.
    pub fn phrases_any_level(mut self, on: bool) -> Self {
        self.phrases_any = on;
        self
    }

    /// Sets the most dictionary tables of each stream of SIMD blocks (`SPEC_DICT.md` 1.3), up to
    /// 4, which is the default, and the literals take at most 3. 0 builds none. Blocks take a
    /// table of the dictionary instead of coding their own, which helps small blocks most, and
    /// saves decoders building a table for each block. Tables are built for the SIMD levels. Each
    /// stream keeps the tables that leave the test samples the fewest tables to build, of those
    /// that don't make them larger, or none.
    pub fn tables(mut self, max: usize) -> Self {
        self.tables = max;
        self
    }

    /// Sets the effort of a build: 1, 2 or 3. The default is 3.
    ///
    /// Effort 1 builds the dictionaries from the samples alone, and takes phrases from up to
    /// 16 MiB of them. Effort 2 takes phrases from up to 64 MiB of the samples, and effort 3 from
    /// up to 4 GiB of them. Both then compress all the input that is not test samples once at each
    /// level with what they built, and improve the dictionaries with what that uses: the phrases
    /// used most get the numbers that cost least, and phrases and content used rarely are left out
    /// or replaced, where the test samples compress better. [`build_stream`](Self::build_stream)
    /// reads the stream once more for that, every block but those of the test samples, and
    /// [`build`](Self::build) takes every training sample.
    ///
    /// Memory grows with the effort, the levels and the concurrency. As a rough guide, with the
    /// default memory of 256 MiB ([`memory`](Self::memory)), a build for one level needs about
    /// 1-2 GB on a few cores, and each further encode at the slowest levels adds a few hundred MB,
    /// so a build on many cores can need several GB. [`concurrency`](Self::concurrency) limits
    /// that.
    pub fn effort(mut self, n: usize) -> Self {
        self.effort = n;
        self
    }

    /// Sets the most bytes of samples that a build holds in memory, spread evenly over the input,
    /// at least 1: [`build_stream`](Self::build_stream) reads that much of the stream, and
    /// [`build`](Self::build) uses that much of the samples. The default is 256 MiB. Where samples
    /// of uneven sizes spread evenly would be fewer than 2, [`build`](Self::build) takes those that
    /// fit, in their order. A build needs a few times that much memory, most at the default effort
    /// (see [`effort`](Self::effort)).
    pub fn memory(mut self, n: u64) -> Self {
        self.memory = n;
        self
    }

    /// Sets how many encodes a build runs at once; 0, the default, runs as many as the host's
    /// available parallelism. Each encode has its own tables, which take up to a few hundred MB
    /// at the slowest levels. Any concurrency builds the same dictionaries.
    pub fn concurrency(mut self, n: usize) -> Self {
        self.concurrency = n;
        self
    }

    /// Builds a dictionary for each level from `samples` of the data that the dictionaries will
    /// compress, such as records or files that are compressed one by one. Each level gets the
    /// dictionary that compresses its blocks best, so levels can get different ones. A dictionary
    /// holds content that blocks copy from as if it came just before them, a phrase book of
    /// strings that blocks copy by number, and for SIMD blocks tables that code their streams
    /// (`SPEC_DICT.md`). The builds are in the order of the levels.
    ///
    /// A quarter of the samples, rounded up, is kept apart to test the dictionaries. They give no
    /// content, phrases or tables, but the builder chooses between options on them, such as how
    /// many phrases to keep, and [`phrase_min_share`](Self::phrase_min_share) counts phrase uses on
    /// them. So their sizes estimate what to expect on other data. A generator with a fixed seed
    /// picks them, so samples in any order test fairly, and the same samples in the same order
    /// give the same dictionaries. Samples should be like the blocks that the dictionaries will
    /// compress. At least 2 are needed, of at most [`MAX_BLOCK_SIZE`] minus the content size each,
    /// and those not kept apart to test need 8 bytes or more in all.
    ///
    /// Within one version of this crate, the same samples and options give the same dictionaries,
    /// whatever the concurrency, and the same as Go's builder of the same version. Other versions
    /// can build other dictionaries, with other IDs, from the same samples.
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::InvalidInput`] if an option, the levels or the samples are out of range.
    pub fn build<S: AsRef<[u8]>>(&self, samples: &[S]) -> io::Result<Vec<DictBuild>> {
        self.validate()?;
        let max = MAX_BLOCK_SIZE - self.content;
        let samples: Vec<&[u8]> = samples.iter().map(AsRef::as_ref).collect();
        if let Some((i, s)) = samples.iter().enumerate().find(|(_, s)| s.len() > max) {
            return Err(invalid(format!(
                "minlz: sample {i} holds {} bytes, more than the {max} that a block after the content can",
                s.len()
            )));
        }
        let samples = samples::test_last(samples::spread(&samples, self.memory));
        // The build joins the samples, which can be the same memory more than once.
        if samples::bytes(&samples) > isize::MAX as u64 {
            return Err(invalid("minlz: samples too large for this platform".into()));
        }
        let lens: Vec<usize> = samples.iter().map(|s| s.len()).collect();
        self.build_samples(&samples.concat(), &lens, false)
    }

    /// Builds a dictionary for each level for the stream of `size` bytes in `r`, as
    /// [`build`](Self::build) does for samples. The dictionaries are fitted to the blocks that a
    /// stream writer with the block size `block_size` and the dictionary writes: blocks of
    /// `block_size` minus the content size. Writers take block sizes of 4 KiB or more;
    /// dictionaries built for smaller blocks suit blocks of that size that
    /// [`Dict::encode`] encodes. The build cuts the stream as if the content takes the most bytes
    /// that [`content_size`](Self::content_size) allows. Where the samples hold too little to fill
    /// that, as on repetitive data, the content is smaller, so the writer writes larger blocks than
    /// those the build sampled and tested.
    ///
    /// The samples are the first MiB of blocks spread evenly over the stream, where dictionaries
    /// help most. A quarter of them, picked as [`build`](Self::build) picks its test samples, is
    /// kept apart to test the dictionaries: as there, they give no content, phrases or tables, but
    /// choose between options, such as which phrases to keep. The stream needs at least 2 blocks,
    /// and 4 or more for a reliable result. The samples not kept apart to test need 8 bytes or more
    /// in all. Blocks of fewer than 64 bytes count as 64 bytes against the
    /// [`memory`](Self::memory), and against the 256 MiB of the tables below.
    ///
    /// Unless the [`effort`](Self::effort) is 1, or the only level is [`Level::SuperFast`], which
    /// has no phrase book, the build then reads every block of the stream but those of the test
    /// samples. For the tables of each SIMD level, the build reads up to 256 MiB of whole blocks
    /// spread evenly over the stream, other than those the test samples start, which it reads
    /// whole if they are larger than the samples. It holds at most 64 MiB of the blocks it reads
    /// at a time.
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::InvalidInput`] if an option, the levels, the block size or the size are out
    /// of range, and the errors of `r`, such as [`io::ErrorKind::UnexpectedEof`] if the stream is
    /// shorter than `size`.
    pub fn build_stream<R: ReadAt + ?Sized>(
        &self,
        r: &R,
        size: u64,
        block_size: usize,
    ) -> io::Result<Vec<DictBuild>> {
        self.validate()?;
        if block_size <= self.content || block_size > MAX_BLOCK_SIZE {
            return Err(invalid(format!(
                "minlz: block size {block_size} out of range: must be more than the content size {}, and at most {MAX_BLOCK_SIZE}",
                self.content
            )));
        }
        let block = (block_size - self.content) as u64;
        if size <= block {
            return Err(invalid(format!(
                "minlz: stream of {size} bytes too small for 2 blocks of {block} bytes"
            )));
        }
        // Sink: pass 2 and the tables read whole blocks of r, but not those of the test samples,
        // the last quarter of the pieces.
        let (data, lens, _pieces) = samples::stream_samples(r, size, block, self.memory)?;
        self.build_samples(&data, &lens, true)
    }

    /// Checks the options and the levels.
    fn validate(&self) -> io::Result<()> {
        let max = super::MAX_DICT_CONTENT_SIZE;
        let share = self.phrase_share;
        let twice = (1..self.levels.len()).find(|&i| self.levels[..i].contains(&self.levels[i]));
        let err = if self.levels.is_empty() {
            "minlz: no levels to build dictionaries for".into()
        } else if let Some(i) = twice {
            format!("minlz: level {:?} given twice", self.levels[i])
        } else if !(MIN_CONTENT..=max).contains(&self.content) {
            format!(
                "minlz: content size {} out of range: must be {MIN_CONTENT}-{max}",
                self.content
            )
        } else if self.phrases > MAX_ENTRIES {
            format!(
                "minlz: {} phrases out of range: must be 0-{MAX_ENTRIES}",
                self.phrases
            )
        } else if !(0.0..=1.0).contains(&share) || share > 0.0 && share < 1e-6 {
            format!("minlz: phrase share {share} out of range: must be 0, or 0.000001-1")
        } else if self.tables > MAX_TABLES {
            format!(
                "minlz: {} tables out of range: must be 0-{MAX_TABLES}",
                self.tables
            )
        } else if !(1..=MAX_EFFORT).contains(&self.effort) {
            format!(
                "minlz: effort {} out of range: must be 1-{MAX_EFFORT}",
                self.effort
            )
        } else if self.memory == 0 {
            "minlz: memory 0 out of range: must be at least 1".into()
        } else {
            return Ok(());
        };
        Err(invalid(err))
    }

    /// Builds the dictionaries of the samples in `data`, of the sizes `lens`, whose last quarter
    /// are the test samples. `per_sample` counts a string once per sample (Go `build`).
    fn build_samples(
        &self,
        data: &[u8],
        lens: &[usize],
        per_sample: bool,
    ) -> io::Result<Vec<DictBuild>> {
        if lens.len() < 2 {
            return Err(invalid(format!(
                "minlz: {} samples within the memory of the build, but at least 2 are needed",
                lens.len()
            )));
        }
        let mut samples = Vec::with_capacity(lens.len());
        let mut rest = data;
        for &n in lens {
            let (s, r) = rest.split_at(n);
            samples.push(s);
            rest = r;
        }
        let (train, test) = samples.split_at(samples.len() * 3 / 4);
        let (train_bytes, test_bytes) = (samples::bytes(train), samples::bytes(test));
        if train_bytes < 8 {
            return Err(invalid(format!(
                "minlz: {train_bytes} bytes in the samples not kept apart to test, but at least 8 are needed"
            )));
        }
        let workers = crate::stream::worker_count(self.concurrency);
        let contents = self.contents(data, lens, per_sample, workers)?;
        // The sizes of the test samples without a dictionary and with the content alone (Go
        // phraseBuilder.start).
        let mut sizes = Vec::with_capacity(self.levels.len());
        for (&level, (content, _)) in self.levels.iter().zip(&contents) {
            let d = Dict::from_content(content, None)?;
            sizes.push((
                encode_all(workers, test, level, None)?,
                encode_all(workers, test, level, Some(&d))?,
            ));
            // Sink: the phrase book candidates that the training samples use at the level.
        }
        // Sink: pass 2 at efforts 2 and 3 (count, refill), which may replace contents, with the
        // parameters that cover selected them with.
        let mut builds = Vec::with_capacity(self.levels.len());
        for ((&level, (content, _)), (without, with_content)) in
            self.levels.iter().zip(&contents).zip(sizes)
        {
            // Go phraseBuilder.finish, without a phrase book. Sink: the phrase book trimmed, and
            // the tables at the SIMD levels.
            let stored = store_smallest(content)?;
            let dict = super::parse(assemble(&stored).into())?;
            let size = check(workers, test, &dict, level)?;
            builds.push(DictBuild {
                level,
                dict,
                without,
                content: with_content,
                phrases: size,
                size,
                stored_content: stored.len(),
                stored_phrases: 0,
                stored_tables: 0,
                train_samples: train.len(),
                test_samples: test.len(),
                train_bytes,
                test_bytes,
            });
        }
        Ok(builds)
    }

    /// Returns the content of each level, selected from the samples by cover's `optimize`, which
    /// tests on their last quarter, and the parameters it selected them with (Go `contents`).
    fn contents(
        &self,
        data: &[u8],
        lens: &[usize],
        per_sample: bool,
        workers: usize,
    ) -> io::Result<Vec<(Vec<u8>, cover::Params)>> {
        let o = cover::OptimizeParams {
            per_sample,
            levels: self.levels.len(),
            workers,
            ..Default::default()
        };
        cover::optimize(data, lens, self.content, &o, |content, test, l| {
            // The content and the samples are within the limits of from_content and encode.
            let d = Dict::from_content(content, None).expect("content within its limit");
            let mut b = Vec::new();
            test.iter()
                .map(|t| {
                    encode(Some(&d), &mut b, t, self.levels[l]).expect("sample within its limit");
                    b.len() as i64
                })
                .sum()
        })
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))
    }
}

/// Returns an [`io::ErrorKind::InvalidInput`] error with the message `msg`.
fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

/// Encodes `src` at `level` with `d`, or without a dictionary, to `dst`, as the builder encodes
/// everything: as Go's builds without assembly encode, as the Rust encoders do, so the builder
/// builds Go's dictionaries (Go `dictEncodeGo`). Sink: the encoders give it what they do.
fn encode(d: Option<&Dict>, dst: &mut Vec<u8>, src: &[u8], level: Level) -> Result<(), Error> {
    match d {
        Some(d) => d.encode(dst, src, level),
        None => block::encode(dst, src, level),
    }
}

/// Calls `f(state, i)` for each `i` below `n` on up to `workers` threads, each with its own state
/// from `init`, and returns the states, or an error of `f`, after which no more calls start (Go
/// `phraseBuilder.parallel`).
fn parallel<S: Send>(
    workers: usize,
    n: usize,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, usize) -> io::Result<()> + Sync,
) -> io::Result<Vec<S>> {
    let next = AtomicUsize::new(0);
    let run = || {
        let mut s = init();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                return Ok(s);
            }
            if let Err(e) = f(&mut s, i) {
                next.store(n, Ordering::Relaxed);
                return Err(e);
            }
        }
    };
    let k = workers.min(n);
    if k <= 1 {
        return run().map(|s| vec![s]);
    }
    thread::scope(|sc| {
        let threads: Vec<_> = (0..k).map(|_| sc.spawn(run)).collect();
        threads
            .into_iter()
            .map(|t| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    })
}

/// Encodes `blocks` at `level` with `d`, or without a dictionary, and returns their total size
/// (Go `phraseBuilder.encode`).
fn encode_all(workers: usize, blocks: &[&[u8]], level: Level, d: Option<&Dict>) -> io::Result<u64> {
    let sizes = parallel(
        workers,
        blocks.len(),
        || (0, Vec::new()),
        |(size, blk), i| {
            encode(d, blk, blocks[i], level)?;
            *size += blk.len() as u64;
            Ok(())
        },
    )?;
    Ok(sizes.iter().map(|s| s.0).sum())
}

/// Encodes the test samples at `level` with `d`, checks that they decode, and returns their size
/// (Go `phraseBuilder.check`).
fn check(workers: usize, test: &[&[u8]], d: &Dict, level: Level) -> io::Result<u64> {
    let sizes = parallel(
        workers,
        test.len(),
        || (0, Vec::new(), Vec::new()),
        |(size, blk, out), i| {
            encode(Some(d), blk, test[i], level)?;
            *size += blk.len() as u64;
            match d.decode(out, blk) {
                Ok(()) if out == test[i] => Ok(()),
                r => Err(io::Error::other(format!(
                    "minlz: test sample {i} doesn't decode with its dictionary: {}",
                    r.map_or_else(|e| e.to_string(), |()| "other bytes".into())
                ))),
            }
        },
    )?;
    Ok(sizes.iter().map(|s| s.0).sum())
}

/// Stores `b` in the smallest of a stored, a MinLZ and a SIMD block at the levels that compress
/// most, the first of equal size (`SPEC_DICT.md` 1.6). A dictionary decodes them once, so their
/// size is what counts (Go `storeSmallest`).
fn store_smallest(b: &[u8]) -> Result<Vec<u8>, Error> {
    let mut best = Vec::new();
    block::encode_uncompressed(&mut best, b);
    let mut blk = Vec::new();
    for level in [
        Level::Smallest,
        Level::Ultra,
        Level::SmallestSimd,
        Level::UltraSimd,
    ] {
        encode(None, &mut blk, b, level)?;
        if blk.len() < best.len() {
            std::mem::swap(&mut best, &mut blk);
        }
    }
    Ok(best)
}

/// Returns a dictionary (`SPEC_DICT.md` 1) of the stored content block `content` (Go
/// `dictAssemble`). Sink: and of a phrase book.
fn assemble(content: &[u8]) -> Vec<u8> {
    let mut b = vec![0; ID_SIZE + 1];
    b.extend_from_slice(content);
    let id = xxh3::hash(&b[ID_SIZE..]);
    b[..ID_SIZE].copy_from_slice(&id.to_le_bytes());
    b
}
