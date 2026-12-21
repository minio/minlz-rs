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
//! each candidate by encoding the test samples at the level, starts a phrase book for the content
//! (phrases.rs), and from effort 2 encodes all the training input with both (pass 2,
//! [`count`](DictBuilder::count)), which numbers the entries by their uses there and replaces
//! content that it read rarely ([`refill`](DictBuilder::refill)). It then trims the phrase book,
//! and at the SIMD levels adds dictionary tables (tables.rs). Each step is tested on the test
//! samples, which give no content, phrases or tables, but choose between options. Pass 2 and the
//! tables step read a stream in batches; every other step works on the samples in memory. With
//! [`whole_input`](DictBuilder::whole_input), all samples build, and every step tests on the whole
//! input, which it reads in batches, and the content is the candidate of cover that does best
//! there ([`whole_contents`](DictBuilder::whole_contents)).
//!
//! Every step encodes as Go's builds without assembly do, so the builder builds Go's dictionaries.
//! The steps after the content take what the encoders do ([`Record`]): the entries they copy, the
//! copies and repeats with the bytes of the content they read, and the streams of SIMD blocks.

use std::cell::RefCell;
use std::collections::HashSet;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use super::{Dict, FLAG_PHRASES, ID_SIZE};
use crate::block::{self, EncodeOptions, Level, MAX_BLOCK_SIZE, Sink};
use crate::{Error, xxh3};

mod cover;
mod phrases;
mod samples;
mod tables;
// Full builds take Miri hours, and the builder has no unsafe code: the encoders it runs are
// tested under Miri on their own.
#[cfg(all(test, not(miri)))]
mod tests;

pub use samples::ReadAt;

/// The default content size.
const CONTENT: usize = 64 << 10;
/// The least content size.
const MIN_CONTENT: usize = 64;
/// The default memory.
const MEMORY: u64 = 256 << 20;
use phrases::MAX_ENTRIES;
/// The most dictionary tables of a stream of SIMD blocks.
const MAX_TABLES: usize = 4;
/// The efforts are 1 to this.
const MAX_EFFORT: usize = 3;

/// A dictionary that [`DictBuilder`] built for a level, and how it did on the test samples: the
/// samples kept apart to test the dictionaries. They give no content, phrases or tables, but choose
/// between options, such as which phrases to keep (see [`DictBuilder::build`]). With
/// [`DictBuilder::whole_input`], the test samples are the whole input.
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
    pub size_without: u64,
    /// The size of the test samples compressed with the content alone.
    pub size_content: u64,
    /// The size of the test samples compressed with the content and the phrase book.
    pub size_phrases: u64,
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
    /// The number of test samples, the same for each level. With [`DictBuilder::whole_input`],
    /// the test samples are every block of the stream, or every sample.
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
/// The options are checked when a build starts. Equivalent to Go's `BuildDicts` and
/// `BuildStreamDicts`, whose options these methods are.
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
///     .max_content_size(1 << 10)
///     .build(&records)
///     .unwrap();
/// let d = &builds[0].dict;
///
/// let mut block = Vec::new();
/// d.encode(&mut block, records[0].as_bytes(), Level::Balanced, None).unwrap();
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
    whole: bool,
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
            whole: false,
        }
    }

    /// Sets the most bytes of content of the dictionaries, from 64 to
    /// [`MAX_DICT_CONTENT_SIZE`](super::MAX_DICT_CONTENT_SIZE). The default is 64 KiB. Blocks of
    /// streams hold the block size minus the content.
    pub fn max_content_size(mut self, n: usize) -> Self {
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
    /// the content alone. With [`min_phrase_share`](Self::min_phrase_share) or
    /// [`max_phrase_book_size`](Self::max_phrase_book_size), a level keeps the entries that they leave
    /// instead of a cut, or none, by the same rules.
    pub fn max_phrases(mut self, max: usize) -> Self {
        self.phrases = max;
        self
    }

    /// Leaves out the entries of phrase books that the test samples use less than `share` of all
    /// their entry uses: 0.001 leaves out those below 0.1%. Shares below 0.000001 can't be set.
    /// The default, 0, leaves out none. Smaller phrase books suit dictionaries that streams
    /// include. A level keeps no phrase book if the entries left don't save enough, as
    /// [`max_phrases`](Self::max_phrases) says.
    pub fn min_phrase_share(mut self, share: f64) -> Self {
        self.phrase_share = share;
        self
    }

    /// Keeps the entries of phrase books that the training samples use most for their size, that
    /// fit in `n` bytes of the dictionary. The default, 0, sets no limit. A level keeps no phrase
    /// book if those entries don't save enough, as [`max_phrases`](Self::max_phrases) says.
    pub fn max_phrase_book_size(mut self, n: usize) -> Self {
        self.phrase_size = n;
        self
    }

    /// Keeps phrase books usable at every level. By default, the phrase book of a level holds only
    /// the entries that the level finds, and [`Level::SuperFastSimd`], [`Level::Fastest`],
    /// [`Level::Balanced`] and their SIMD levels find fewer than [`Level::Smallest`] and
    /// [`Level::Ultra`]: none shorter than 6 bytes, 8 at [`Level::SuperFastSimd`], and one of those
    /// that start alike. With `on`, their phrase books also hold the entries that
    /// [`Level::Smallest`] uses, after their own, which makes them larger. A level keeps its own
    /// entries as without the option, [`min_phrase_share`](Self::min_phrase_share) included, and
    /// the entries of [`Level::Smallest`] that it doesn't keep follow, as many as
    /// [`max_phrases`](Self::max_phrases) and
    /// [`max_phrase_book_size`](Self::max_phrase_book_size) allow.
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
    pub fn max_tables(mut self, max: usize) -> Self {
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

    /// Sets how many encodes a build runs at once, each on its own thread with its own tables,
    /// which take up to a few hundred MB at the slowest levels. 0, the default, and anything more
    /// run as many as the host's available parallelism. Any concurrency builds the same
    /// dictionaries.
    pub fn concurrency(mut self, n: usize) -> Self {
        self.concurrency = n;
        self
    }

    /// Fits the dictionaries to the input itself, for dictionaries that will compress that input
    /// alone, such as a large file compressed once with a dictionary of its own. With `on`, no
    /// samples are kept apart to test: the dictionaries are built from all samples, and each
    /// choice is tested on the whole input: every block of the stream of
    /// [`build_stream`](Self::build_stream), or every sample of [`build`](Self::build), also those
    /// beyond the [`memory`](Self::memory). The choices count the bytes that the content and the
    /// phrase book take in the dictionary, as a stream that includes it holds them. The levels
    /// keep their rules for phrase books (see [`max_phrases`](Self::max_phrases)). From effort 2,
    /// the build also counts the uses of phrases on the whole input.
    ///
    /// That compresses the whole input about 100 times at each level, most of them to choose the
    /// content, so builds take far longer on large input. A stream is read in batches of 64 MiB,
    /// or of one block for each encode that runs at once
    /// ([`concurrency`](Self::concurrency)) if that is more.
    pub fn whole_input(mut self, on: bool) -> Self {
        self.whole = on;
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
    /// many phrases to keep, and [`min_phrase_share`](Self::min_phrase_share) counts phrase uses on
    /// them. So their sizes estimate what to expect on other data. A generator with a fixed seed
    /// picks them, so samples in any order test fairly, and the same samples in the same order
    /// give the same dictionaries. [`whole_input`](Self::whole_input) keeps none apart, and fits
    /// the dictionaries to the samples themselves. Samples should be like the blocks that the
    /// dictionaries will compress. At least 2 are needed, of at most [`MAX_BLOCK_SIZE`] minus the
    /// content size each, and those not kept apart to test need 8 bytes or more in all.
    ///
    /// Within one version of this crate, the same samples and options give the same dictionaries,
    /// whatever the concurrency. Other versions can build other dictionaries, with other IDs, from
    /// the same samples.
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
        let input = samples;
        let mut samples = samples::spread(&input, self.memory);
        if !self.whole {
            samples = samples::test_last(samples);
        }
        // The build joins the samples, which can be the same memory more than once.
        if samples::bytes(&samples) > isize::MAX as u64 {
            return Err(invalid("minlz: samples too large for this platform".into()));
        }
        let lens: Vec<usize> = samples.iter().map(|s| s.len()).collect();
        self.build_samples(&samples.concat(), &lens, None, &input)
    }

    /// Builds a dictionary for each level for the stream of `size` bytes in `r`, as
    /// [`build`](Self::build) does for samples. The dictionaries are fitted to the blocks that a
    /// stream writer with the block size `block_size` and the dictionary writes: blocks of
    /// `block_size` minus the content size. Writers take block sizes of 4 KiB or more;
    /// dictionaries built for smaller blocks suit blocks of that size that
    /// [`Dict::encode`] encodes. The build cuts the stream as if the content takes the most bytes
    /// that [`max_content_size`](Self::max_content_size) allows. Where the samples hold too little to fill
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
    /// With [`whole_input`](Self::whole_input), no samples are kept apart, and the build tests on
    /// every block of the stream, which it reads many times.
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::InvalidInput`] if an option, the levels, the block size or the size are out
    /// of range, and the errors of `r`, such as [`io::ErrorKind::UnexpectedEof`] if bytes that the
    /// build reads are past the end of `r`. The build need not read the end of the stream, so a
    /// stream shorter than `size` need not give an error.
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
        let (data, lens, pieces) =
            samples::stream_samples(r, size, block, self.memory, !self.whole)?;
        let stream = Stream {
            r: &r,
            size,
            block,
            test: if self.whole {
                Vec::new()
            } else {
                pieces[pieces.len() * 3 / 4..].to_vec()
            },
        };
        self.build_samples(&data, &lens, Some(&stream), &[])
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
    /// are the test samples, or with whole_input of all samples, of `stream` if they are its
    /// samples, or else of the samples `input`, which whole_input tests on (Go `build`).
    fn build_samples(
        &self,
        data: &[u8],
        lens: &[usize],
        stream: Option<&Stream<'_>>,
        input: &[&[u8]],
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
        let (train, test) = samples.split_at(if self.whole {
            samples.len()
        } else {
            samples.len() * 3 / 4
        });
        let train_bytes = samples::bytes(train);
        if train_bytes < 8 {
            return Err(invalid(format!(
                "minlz: {train_bytes} bytes in the samples not kept apart to test, but at least 8 are needed"
            )));
        }
        // The encodes are CPU bound, so more threads than CPUs would only take memory.
        let cpus = crate::stream::worker_count(0);
        let workers = match self.concurrency {
            0 => cpus,
            n => n.min(cpus),
        };
        // The test blocks (Go `testBlocks`).
        let tests = match stream {
            _ if !self.whole => Blocks::Mem(test),
            Some(s) => Blocks::Stream(s, s.size, READ_BATCH.max(workers as u64 * s.block)),
            None => Blocks::Mem(input),
        };
        let (test_samples, test_bytes) = match stream {
            _ if !self.whole => (test.len(), samples::bytes(test)),
            Some(s) => (s.size.div_ceil(s.block) as usize, s.size),
            None => (input.len(), samples::bytes(input)),
        };
        let block = train
            .iter()
            .map(|t| t.len())
            .chain(stream.map(|s| s.block as usize))
            .max()
            .unwrap_or(0);
        let pb = phrases::PhraseBuilder::new(self, workers, train, tests, block);
        // Stream samples count a string once per sample.
        let mut contents = self.contents(&pb, data, lens, stream.is_some(), workers)?;
        let (mut sizes, mut books, mut uses, mut others) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (&level, (content, _)) in self.levels.iter().zip(&contents) {
            let d = Dict::from_content(content, None)?;
            sizes.push((
                encode_all(workers, &pb.test, level, None)?,
                encode_all(workers, &pb.test, level, Some(&d))?,
            ));
            let ((b, u), o) = pb.book(content, level)?;
            books.push(b);
            uses.push(u);
            others.push(o);
        }
        // How many times more bytes pass 2 counted than the phrase books were refined on.
        let mut scale = 1;
        if self.effort >= 2 {
            let blocks = match stream {
                _ if self.whole => pb.test,
                Some(s) => Blocks::Stream(s, s.size, READ_BATCH),
                None => Blocks::Mem(train),
            };
            let (counts, n) = self.count(workers, &blocks, &contents, &books)?;
            scale = (n / samples::bytes(&pb.train).max(1)).max(1);
            for ((b, u), c) in books.iter_mut().zip(&mut uses).zip(&counts) {
                (*b, *u) = phrases::by_uses(b, &c.uses);
            }
            let train_lens = &lens[..train.len()];
            let train_data = &data[..train_bytes as usize];
            self.refill(
                workers,
                (train_data, train_lens),
                &pb,
                &mut contents,
                &counts,
                n,
                &books,
                &mut sizes,
            )?;
        }
        let mut builds = Vec::with_capacity(self.levels.len());
        for (i, &level) in self.levels.iter().enumerate() {
            let (without, with_content) = sizes[i];
            let content = &contents[i].0;
            let (mut dict, stored_content, stored_phrases) = pb.finish(
                content,
                &books[i],
                &uses[i],
                &others[i],
                level,
                scale,
                with_content,
            )?;
            let (mut phrases, mut stored_tables) = (None, 0);
            if self.tables > 0 && level.is_simd() {
                // The tables come last, as they fit the blocks that the content and the phrase
                // book leave.
                let (tr, te) = match stream {
                    Some(s) => {
                        let tr = Blocks::Stream(
                            s,
                            samples::piece_budget(TABLE_BYTES, s.block),
                            READ_BATCH,
                        );
                        // With whole_input, the test blocks are whole already.
                        let whole = s.block > samples::BLOCK_START && !self.whole;
                        (tr, if whole { Blocks::Test(s) } else { pb.test })
                    }
                    None => (Blocks::Mem(train), pb.test),
                };
                let (section, st) =
                    tables::build_tables(&dict, &tr, &te, level, self.tables, workers)?;
                phrases = Some(st.test[0]);
                if matches!(te, Blocks::Test(_)) {
                    // The tables were tested on the whole blocks that the test samples start.
                    phrases = Some(encode_all(workers, &pb.test, level, Some(&dict))?);
                }
                if let Some(section) = section {
                    dict = tables::with_tables(&dict, Some(&section))?;
                    stored_tables = uvarint_len(section.len()) + section.len();
                }
            }
            let size = check(workers, &pb.test, &dict, level)?;
            builds.push(DictBuild {
                level,
                dict,
                size_without: without,
                size_content: with_content,
                size_phrases: phrases.unwrap_or(size),
                size,
                stored_content,
                stored_phrases,
                stored_tables,
                train_samples: train.len(),
                test_samples,
                train_bytes,
                test_bytes,
            });
        }
        Ok(builds)
    }

    /// Pass 2: encodes blocks at each level with its content and phrase book, and returns what the
    /// blocks used, and their size. Stored blocks use nothing. Levels without a phrase book or
    /// copies to count are left out. Without a level to count, it reads no blocks, and returns a
    /// size of 0: the size only scales what is counted (Go `count`).
    ///
    /// Memory: for each worker and level, a count of each entry and each byte of the content, and
    /// an encoded block, and the blocks of a batch of a stream.
    fn count(
        &self,
        workers: usize,
        blocks: &Blocks<'_>,
        contents: &[(Vec<u8>, cover::Params)],
        books: &[Vec<&[u8]>],
    ) -> io::Result<(Vec<Count>, u64)> {
        let mut ls = Vec::new();
        let mut ds = Vec::new();
        let mut counts: Vec<Count> = (0..self.levels.len()).map(|_| Count::default()).collect();
        for (l, &level) in self.levels.iter().enumerate() {
            let content = &contents[l].0;
            let reads = !content.is_empty() && copies_known(level, !books[l].is_empty());
            if books[l].is_empty() && !reads {
                continue;
            }
            ls.push(l);
            ds.push(phrases::temp(content, &books[l])?);
            counts[l].uses = vec![0; books[l].len()];
            if reads {
                // Each span adds 1 at its start and takes it off after its end, so the sums from
                // the start count the reads.
                counts[l].reads = vec![0; content.len() + 1];
            }
        }
        if ls.is_empty() {
            return Ok((counts, 0));
        }
        let mut n = 0;
        blocks.each(|bs| {
            n += samples::bytes(bs);
            let states = parallel(
                workers,
                bs.len() * ls.len(),
                || (Vec::new(), Record::default(), Vec::<Count>::new()),
                |(dst, rec, wc), i| {
                    if wc.is_empty() {
                        *wc = counts.iter().map(Count::zero_like).collect();
                    }
                    let k = i % ls.len();
                    let l = ls[k];
                    rec.content = if counts[l].reads.is_empty() {
                        0
                    } else {
                        contents[l].0.len()
                    };
                    encode_rec(Some(&ds[k]), dst, bs[i / ls.len()], self.levels[l], rec)?;
                    if phrases::stored(dst) {
                        return Ok(());
                    }
                    let c = &mut wc[l];
                    for &e in &rec.ents {
                        c.uses[e as usize] += 1;
                    }
                    for &(pos, len) in &rec.spans {
                        c.reads[pos as usize] += 1;
                        c.reads[(pos + len) as usize] -= 1;
                    }
                    Ok(())
                },
            )?;
            for (_, _, wc) in states {
                for (c, w) in counts.iter_mut().zip(wc) {
                    for (a, b) in c.uses.iter_mut().zip(w.uses) {
                        *a += b;
                    }
                    for (a, b) in c.reads.iter_mut().zip(w.reads) {
                        *a += b;
                    }
                }
            }
            Ok(())
        })?;
        for c in &mut counts {
            if !c.reads.is_empty() {
                for i in 1..c.reads.len() {
                    c.reads[i] += c.reads[i - 1];
                }
                c.reads.pop();
            }
        }
        Ok((counts, n))
    }

    /// Replaces the bytes of the content of each level that copies and repeats read less than
    /// once per [`REFILL_PER`] of the n bytes of pass 2, in runs of at least [`REFILL_RUN`], by
    /// content that cover selects with the parameters of the level from the d-mers that the rest
    /// lacks, in front of the rest. Each level takes the new content if that makes the test
    /// blocks of pb smaller with its phrase book, with the bytes the content takes
    /// ([`PhraseBuilder::stored`](phrases::PhraseBuilder::stored)), and then sets the size with
    /// the content alone in sizes again (Go `refill`).
    #[allow(clippy::too_many_arguments)]
    fn refill(
        &self,
        workers: usize,
        (data, lens): (&[u8], &[usize]),
        pb: &phrases::PhraseBuilder<'_>,
        contents: &mut [(Vec<u8>, cover::Params)],
        counts: &[Count],
        n: u64,
        books: &[Vec<&[u8]>],
        sizes: &mut [(u64, u64)],
    ) -> io::Result<()> {
        let below = (n / REFILL_PER).max(1) as i64;
        let mut ls = Vec::new();
        let mut keeps = Vec::new();
        for (l, c) in counts.iter().enumerate() {
            if c.reads.is_empty() {
                continue;
            }
            let (content, params) = &contents[l];
            let mut keep = Vec::with_capacity(content.len());
            let mut i = 0;
            while i < content.len() {
                let mut j = i + 1;
                if c.reads[i] < below {
                    while j < content.len() && c.reads[j] < below {
                        j += 1;
                    }
                    if j - i >= REFILL_RUN {
                        i = j;
                        continue;
                    }
                }
                keep.extend_from_slice(&content[i..j]);
                i = j;
            }
            let free = content.len() - keep.len();
            if free >= params.d {
                ls.push(l);
                keeps.push((keep, free, *params));
            }
        }
        if ls.is_empty() {
            return Ok(());
        }
        let wants: Vec<(&[u8], usize, cover::Params)> =
            keeps.iter().map(|(k, f, p)| (&k[..], *f, *p)).collect();
        let adds = cover::refill(data, lens, &wants)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        for ((&l, add), (keep, _, _)) in ls.iter().zip(adds).zip(&keeps) {
            let level = self.levels[l];
            let next = [&add[..], keep].concat();
            let before = phrases::temp(&contents[l].0, &books[l])?;
            let after = phrases::temp(&next, &books[l])?;
            // The phrase book is the same for both.
            if encode_all(workers, &pb.test, level, Some(&after))?
                + pb.stored(&next, &[], &[], level)
                >= encode_all(workers, &pb.test, level, Some(&before))?
                    + pb.stored(&contents[l].0, &[], &[], level)
            {
                continue;
            }
            let d = Dict::from_content(&next, None)?;
            sizes[l].1 = encode_all(workers, &pb.test, level, Some(&d))?;
            contents[l].0 = next;
        }
        Ok(())
    }

    /// Returns the content of each level, selected from the samples by cover's `optimize`, which
    /// tests on their last quarter, or with whole_input by
    /// [`whole_contents`](Self::whole_contents), and the parameters it selected them with (Go
    /// `contents`).
    fn contents(
        &self,
        pb: &phrases::PhraseBuilder<'_>,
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
        if self.whole {
            return self.whole_contents(pb, data, lens, &o, workers);
        }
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

    /// Returns the content of each level, of those that cover selects from the samples with the
    /// candidates of `o`, that compresses the test blocks of pb least, with the bytes it takes in
    /// a dictionary, and the parameters it was selected with. Ties go to the first candidate, as
    /// in cover's `optimize` (Go `wholeContents`).
    fn whole_contents(
        &self,
        pb: &phrases::PhraseBuilder<'_>,
        data: &[u8],
        lens: &[usize],
        o: &cover::OptimizeParams,
        workers: usize,
    ) -> io::Result<Vec<(Vec<u8>, cover::Params)>> {
        let cands = cover::candidates(data, lens, self.content, o)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let mut best: Vec<Option<(u64, usize)>> = vec![None; self.levels.len()];
        for (i, (c, _)) in cands.iter().enumerate() {
            let d = Dict::from_content(c, None)?;
            // Without entries, the level doesn't change the bytes.
            let stored = pb.stored(c, &[], &[], self.levels[0]);
            for (b, &level) in best.iter_mut().zip(&self.levels) {
                let size = encode_all(workers, &pb.test, level, Some(&d))? + stored;
                if b.is_none_or(|b| size < b.0) {
                    *b = Some((size, i));
                }
            }
        }
        Ok(best
            .into_iter()
            .map(|b| cands[b.expect("a candidate for each level").1].clone())
            .collect())
    }
}

/// Returns an [`io::ErrorKind::InvalidInput`] error with the message `msg`.
fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

/// The fewest bytes in a row of the content that pass 2 read too rarely, which refill replaces
/// (Go `dictRefillRun`).
const REFILL_RUN: usize = 32;

/// The bytes of pass 2 for each read that a byte of the content needs to be kept, which is at
/// least 1 read. In Go, on the 10 GB cockroach log at 1 MiB blocks, keeping bytes read 100 times
/// made the test samples 0.03-0.05% smaller, against 0.01% for bytes read once; at 1000 times,
/// half the content was replaced, and tested larger (Go `dictRefillPer`).
const REFILL_PER: u64 = 64 << 20;

/// The most bytes of the blocks of a stream that the tables step encodes for training. In Go, 1
/// GiB compressed streams of 1 and 4 MiB blocks only 0.02% better than 256 MiB, for 4 times the
/// time (Go `dictTableBytes`).
const TABLE_BYTES: u64 = 256 << 20;

/// Returns the size of the uvarint of v.
fn uvarint_len(v: usize) -> usize {
    (usize::BITS - (v | 1).leading_zeros()).div_ceil(7) as usize
}

/// The most bytes of blocks that the builder reads of a stream at once, unless a block is larger,
/// or with whole_input, the test blocks take a block for each worker (Go `dictReadBatch`).
const READ_BATCH: u64 = 64 << 20;

/// Reports whether the encoders of level report their copies: those of Smallest, Ultra and the
/// SIMD levels, and of Balanced in blocks with a phrase book (Go `dictCopiesKnown`).
fn copies_known(level: Level, phrases: bool) -> bool {
    matches!(level, Level::Smallest | Level::Ultra)
        || level.is_simd()
        || level == Level::Balanced && phrases
}

/// What pass 2 counted at a level: the uses of each entry of the phrase book, and where the
/// encoders of the level report copies ([`copies_known`]), the copies and repeats that read each
/// byte of the content (Go `dictCount`).
#[derive(Default)]
struct Count {
    uses: Vec<u64>,
    reads: Vec<i64>,
}

impl Count {
    /// Returns counts of zeros of the sizes of c.
    fn zero_like(c: &Count) -> Count {
        Count {
            uses: vec![0; c.uses.len()],
            reads: vec![0; c.reads.len()],
        }
    }
}

/// The stream of [`DictBuilder::build_stream`], whose whole blocks pass 2 reads (Go `dictStream`).
struct Stream<'r> {
    r: &'r dyn ReadAt,
    size: u64,
    block: u64,
    /// Where the test samples are.
    test: Vec<samples::Piece>,
}

/// The blocks that the builder encodes: the test blocks, and those of pass 2 and the tables step
/// (Go `dtBlocks`).
#[derive(Clone, Copy)]
enum Blocks<'a> {
    /// Samples in memory.
    Mem(&'a [&'a [u8]]),
    /// The whole blocks of a stream spread evenly over it, at most the budget, but not those of
    /// the test samples (Go `dictStream.blocks`), read up to the batch of bytes at a time.
    Stream(&'a Stream<'a>, u64, u64),
    /// The whole blocks of a stream that its test samples start.
    Test(&'a Stream<'a>),
}

impl Blocks<'_> {
    /// Gives f the blocks, in order, some at a time: those of a stream up to its batch of bytes
    /// of them at a time, [`READ_BATCH`] for the test samples, or one block (Go `dtMem` and
    /// `dictRead`). The blocks of a stream are listed for each read.
    fn each(&self, mut f: impl FnMut(&[&[u8]]) -> io::Result<()>) -> io::Result<()> {
        let (s, pieces, batch) = match *self {
            Blocks::Mem([]) => return Ok(()),
            Blocks::Mem(b) => return f(b),
            Blocks::Stream(s, budget, batch) => {
                let test: HashSet<u64> = s.test.iter().map(|p| p.off).collect();
                let pieces: Vec<samples::Piece> = samples::pieces(s.size, s.block, s.block, budget)
                    .into_iter()
                    .filter(|p| !test.contains(&p.off))
                    .collect();
                (s, pieces, batch)
            }
            Blocks::Test(s) => {
                let pieces = s.test.iter().map(|p| samples::Piece {
                    off: p.off,
                    n: s.block.min(s.size - p.off),
                });
                (s, pieces.collect(), READ_BATCH)
            }
        };
        let mut buf = Vec::new();
        let mut ps = &pieces[..];
        while !ps.is_empty() {
            let (mut n, mut size) = (1, ps[0].n);
            while n < ps.len() && size + ps[n].n <= batch {
                (size, n) = (size + ps[n].n, n + 1);
            }
            buf.resize(size as usize, 0);
            let mut blocks = Vec::with_capacity(n);
            let mut rest = &mut buf[..];
            for p in &ps[..n] {
                let (blk, r) = rest.split_at_mut(p.n as usize);
                s.r.read_exact_at(blk, p.off)?;
                blocks.push(&*blk);
                rest = r;
            }
            f(&blocks)?;
            ps = &ps[n..];
        }
        Ok(())
    }
}

/// What the encoders did with a block, for the builder (Go `dictSink`). [`encode_rec`] resets it
/// before each block.
#[derive(Default)]
struct Record {
    /// The number of each entry of the phrase book that the block copies, in block order.
    ents: Vec<u16>,
    /// If set, gets each copy and repeat, in block order.
    copies: Option<Vec<CopyOp>>,
    /// If above 0, the size of the content, and spans gets the bytes of it that copies and repeats
    /// read: their start and length.
    content: usize,
    spans: Vec<(u32, u32)>,
    /// If set, streams gets the streams of SIMD blocks that put can code, for the tables step.
    tables: bool,
    streams: Vec<tables::TableEnt>,
}

impl Record {
    const fn new() -> Record {
        Record {
            ents: Vec::new(),
            copies: None,
            content: 0,
            spans: Vec::new(),
            tables: false,
            streams: Vec::new(),
        }
    }
}

/// A copy, or a repeat of the offset before, of n bytes at offset off that starts at pos in the
/// block.
#[derive(Clone, Copy)]
struct CopyOp {
    pos: u32,
    n: u32,
    off: u32,
    repeat: bool,
}

thread_local! {
    /// The record of the block that [`encode_rec`] encodes on this thread.
    static RECORD: RefCell<Record> = const { RefCell::new(Record::new()) };
    /// The record of the parse that LevelUltraSimd's fallback forked from (see [`Sink::fork`]).
    static FORKED: RefCell<Record> = const { RefCell::new(Record::new()) };
}

/// The sink of the builder, which gives the encoders [`RECORD`].
struct Recorder;

impl Sink for Recorder {
    const ON: bool = true;

    fn entry(idx: usize) {
        RECORD.with_borrow_mut(|r| r.ents.push(idx as u16));
    }

    fn copy(pos: usize, n: usize, off: usize, repeat: bool) {
        RECORD.with_borrow_mut(|r| {
            if let Some(c) = &mut r.copies {
                c.push(CopyOp {
                    pos: pos as u32,
                    n: n as u32,
                    off: off as u32,
                    repeat,
                });
            }
            // A copy reads at most the content and the block before it.
            let from = (r.content + pos).wrapping_sub(off);
            if r.content > 0 && from < r.content {
                r.spans.push((from as u32, n.min(r.content - from) as u32));
            }
        });
    }

    fn copies() -> bool {
        RECORD.with_borrow(|r| r.content > 0 || r.copies.is_some())
    }

    fn stream(
        layout: usize,
        h: &[u64],
        mode: usize,
        size: usize,
        fast_code: usize,
        table_bits: usize,
        lit_save: u32,
    ) {
        RECORD.with_borrow_mut(|r| {
            if r.tables {
                r.streams.push(tables::TableEnt {
                    layout,
                    mode,
                    size,
                    h: h.to_vec(),
                    fast_code,
                    table_bits,
                    lit_save,
                });
            }
        });
    }

    fn fork() {
        // The forked parse takes the settings, but no copies.
        RECORD.with_borrow_mut(|r| {
            let parse = Record {
                content: r.content,
                tables: r.tables,
                ..Record::default()
            };
            FORKED.set(std::mem::replace(r, parse));
        });
    }

    fn join(keep: bool) {
        let mut r = FORKED.take();
        RECORD.with_borrow_mut(|parse| {
            if keep {
                r.ents = std::mem::take(&mut parse.ents);
                r.spans = std::mem::take(&mut parse.spans);
                r.streams = std::mem::take(&mut parse.streams);
            }
            *parse = r;
        });
    }
}

/// Encodes `src` at `level` with `d`, or without a dictionary, to `dst`, as the builder encodes
/// everything: as Go's builds without assembly encode, as the Rust encoders do, so the builder
/// builds Go's dictionaries. The output doesn't depend on whether rec takes what the encoders do,
/// so encodes that need only sizes take this.
fn encode(d: Option<&Dict>, dst: &mut Vec<u8>, src: &[u8], level: Level) -> Result<(), Error> {
    match d {
        Some(d) => d.encode(dst, src, level, None),
        None => block::encode(dst, src, level),
    }
}

/// [`encode`], which gives rec what the encoders do, after resetting it but for its settings (Go
/// `dictEncodeGo`).
fn encode_rec(
    d: Option<&Dict>,
    dst: &mut Vec<u8>,
    src: &[u8],
    level: Level,
    rec: &mut Record,
) -> Result<(), Error> {
    rec.ents.clear();
    rec.spans.clear();
    rec.streams.clear();
    if let Some(c) = &mut rec.copies {
        c.clear();
    }
    let Some(d) = d else {
        return encode(d, dst, src, level);
    };
    dst.clear();
    RECORD.with_borrow_mut(|r| std::mem::swap(r, rec));
    let res = if level.is_simd() {
        super::encode::encode_simd_sink::<Recorder>(d, dst, src, level, &EncodeOptions::new())
    } else {
        super::encode::encode_minlz_sink::<Recorder>(d, dst, src, level)
    };
    RECORD.with_borrow_mut(|r| std::mem::swap(r, rec));
    res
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

/// Calls `f(state, i, block)` with the number and the bytes of each of `blocks`, a batch at a time
/// as [`parallel`] does, and gives `done` the states of each batch (Go `phraseBuilder.each`).
fn each<S: Send>(
    workers: usize,
    blocks: &Blocks<'_>,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, usize, &[u8]) -> io::Result<()> + Sync,
    mut done: impl FnMut(Vec<S>),
) -> io::Result<()> {
    let mut first = 0;
    blocks.each(|bs| {
        done(parallel(workers, bs.len(), &init, |s, i| {
            f(s, first + i, bs[i])
        })?);
        first += bs.len();
        Ok(())
    })
}

/// Encodes `blocks` at `level` with `d`, or without a dictionary, and returns their total size
/// (Go `phraseBuilder.encode`).
fn encode_all(
    workers: usize,
    blocks: &Blocks<'_>,
    level: Level,
    d: Option<&Dict>,
) -> io::Result<u64> {
    let mut total = 0;
    each(
        workers,
        blocks,
        || (0, Vec::new()),
        |(size, blk), _, src| {
            encode(d, blk, src, level)?;
            *size += blk.len() as u64;
            Ok(())
        },
        |sizes| total += sizes.iter().map(|s| s.0).sum::<u64>(),
    )?;
    Ok(total)
}

/// Encodes the test blocks at `level` with `d`, checks that they decode, and returns their size
/// (Go `phraseBuilder.check`).
fn check(workers: usize, test: &Blocks<'_>, d: &Dict, level: Level) -> io::Result<u64> {
    let mut total = 0;
    each(
        workers,
        test,
        || (0, Vec::new(), Vec::new()),
        |(size, blk, out), i, src| {
            encode(Some(d), blk, src, level)?;
            *size += blk.len() as u64;
            match d.decode(out, blk) {
                Ok(()) if out == src => Ok(()),
                r => Err(io::Error::other(format!(
                    "minlz: test sample {i} doesn't decode with its dictionary: {}",
                    r.map_or_else(|e| e.to_string(), |()| "other bytes".into())
                ))),
            }
        },
        |sizes| total += sizes.iter().map(|s| s.0).sum::<u64>(),
    )?;
    Ok(total)
}

/// Stores `b` in the smallest of a stored, a classic and a SIMD block at the levels that compress
/// most, the first of equal size (`SPEC_DICT.md` 1.6). A dictionary decodes them once, so their
/// size is what counts (Go `storeSmallest`). b, a content or a phrase book, fits in a block.
fn store_smallest(b: &[u8]) -> Vec<u8> {
    let mut best = Vec::new();
    block::encode_uncompressed(&mut best, b);
    let mut blk = Vec::new();
    for level in [
        Level::Smallest,
        Level::Ultra,
        Level::SmallestSimd,
        Level::UltraSimd,
    ] {
        block::encode(&mut blk, b, level).expect("a content or phrase book fits in a block");
        if blk.len() < best.len() {
            std::mem::swap(&mut best, &mut blk);
        }
    }
    best
}

/// Returns a dictionary (`SPEC_DICT.md` 1) of the stored content block `content`, and the phrase
/// book section `book`, if any (Go `dictAssemble`).
fn assemble(content: &[u8], book: Option<&[u8]>) -> Vec<u8> {
    let mut b = vec![0; ID_SIZE + 1];
    if let Some(book) = book {
        b[ID_SIZE] = FLAG_PHRASES;
        b.extend_from_slice(book);
    }
    b.extend_from_slice(content);
    let id = xxh3::hash(&b[ID_SIZE..]);
    b[..ID_SIZE].copy_from_slice(&id.to_le_bytes());
    b
}
