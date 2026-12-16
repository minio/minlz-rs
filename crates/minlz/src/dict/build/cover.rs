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
// Based on zstd v1.5.7 lib/dictBuilder/fastcover.c and cover.c,
// Copyright (c) Meta Platforms, Inc. and affiliates, released under BSD License, see LICENSE-zstd.

//! Dictionary content selected from samples with a port of zstd's fastCover (Go `internal/cover`).
//!
//! The samples come as zstd takes them: concatenated in `data`, with the length of each in `lens`.
//! The builder reads the samples of a stream into one buffer, so the training needs no copy of them.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

// The tests read files, and fastCover has no unsafe code for Miri to check.
#[cfg(all(test, not(miri)))]
mod tests;

/// The fastCover parameters, named as in zstd.
///
/// Memory: 2^f u32 d-mer counts and 2^f u16 window counts, 6 MiB at f = 20, besides the samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Params {
    /// Segment size, d up to the content size.
    pub(super) k: usize,
    /// D-mer size, 6 or 8.
    pub(super) d: usize,
    /// Log2 of the number of d-mer counts, 1-31.
    pub(super) f: u32,
    /// Count every accel-th d-mer of each sample, 1-10.
    pub(super) accel: usize,
    /// Count a d-mer at most once per sample, as zstd's COVER does, instead of at each occurrence:
    /// a sample finds its own repeats, so a dictionary helps it only with the first. It takes
    /// 2^f u32 more.
    pub(super) per_sample: bool,
}

impl Params {
    /// Segment size k and d-mer size d, with zstd's defaults f = 20 and accel = 1.
    #[cfg(test)]
    pub(super) fn new(k: usize, d: usize) -> Self {
        Params {
            k,
            d,
            f: 20,
            accel: 1,
            per_sample: false,
        }
    }

    fn check(&self, size: usize) -> Result<(), Error> {
        let ok = matches!(self.d, 6 | 8)
            && (self.d..=size).contains(&self.k)
            && (1..=31).contains(&self.f)
            && (1..=10).contains(&self.accel);
        if ok { Ok(()) } else { Err(Error::Params) }
    }
}

/// The candidates [`optimize`] tries, as in zstd's `ZDICT_optimizeTrainFromBuffer_fastCover`.
#[derive(Clone, Copy, Debug)]
pub(super) struct OptimizeParams {
    /// Segment size. None tries 50 to 2000 in `steps` steps.
    pub(super) k: Option<usize>,
    /// D-mer size. None tries 6 and 8.
    pub(super) d: Option<usize>,
    /// Steps of k when k is None.
    pub(super) steps: usize,
    /// As in [`Params`].
    pub(super) f: u32,
    /// As in [`Params`].
    pub(super) accel: usize,
    /// As in [`Params`].
    pub(super) per_sample: bool,
    /// Levels each candidate is scored at, which each choose a candidate.
    pub(super) levels: usize,
    /// Candidates built and scored at once.
    pub(super) workers: usize,
}

impl Default for OptimizeParams {
    fn default() -> Self {
        OptimizeParams {
            k: None,
            d: None,
            steps: 40,
            f: 20,
            accel: 1,
            per_sample: false,
            levels: 1,
            workers: 1,
        }
    }
}

/// Errors of `fast_cover`, [`refill`], [`optimize`] and [`candidates`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Error {
    /// Parameters out of range for the content size; for [`optimize`] and [`candidates`], every
    /// candidate.
    Params,
    /// The training samples hold fewer than 8 bytes.
    Samples,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::Params => "cover: invalid parameters for the content size",
            Error::Samples => "cover: training samples must hold at least 8 bytes",
        })
    }
}

impl std::error::Error for Error {}

/// Returns up to size bytes of content selected from the samples.
/// Segments are added from the back, so the most valuable come last.
///
/// zstd selects the same bytes, then makes room for its header within size by keeping the front:
/// the content of a zstd dictionary trained with the same samples, parameters and maximum size is
/// a prefix of this content.
#[cfg(test)]
pub(super) fn fast_cover(
    data: &[u8],
    lens: &[usize],
    size: usize,
    p: &Params,
) -> Result<Vec<u8>, Error> {
    p.check(size)?;
    if data.len() < 8 {
        return Err(Error::Samples);
    }
    let mut t = Trainer::new(data, lens, p);
    let mut freqs = std::mem::take(&mut t.freqs);
    let mut seg = vec![0; freqs.len()];
    Ok(t.build(size, p.k, &mut freqs, &mut seg))
}

/// Returns for each `(keep, size, params)` up to size bytes of content that `fast_cover` selects
/// from the samples with params, from the d-mers that keep doesn't have: content to add to keep.
/// The params must have the same f, accel and per_sample. Each size of d-mers is counted once.
pub(super) fn refill(
    data: &[u8],
    lens: &[usize],
    wants: &[(&[u8], usize, Params)],
) -> Result<Vec<Vec<u8>>, Error> {
    if data.len() < 8 {
        return Err(Error::Samples);
    }
    let mut ts: [Option<Trainer<'_>>; 2] = [None, None];
    wants
        .iter()
        .map(|&(keep, size, p)| {
            let p = Params {
                k: p.k.min(size),
                ..p
            };
            p.check(size)?;
            let t = ts[p.d / 8].get_or_insert_with(|| Trainer::new(data, lens, &p));
            let mut freqs = t.freqs.clone();
            // The hash of a 6-byte d-mer loads 8 bytes and drops the last 2.
            let mut pad = keep.to_vec();
            pad.extend([0, 0]);
            for j in 0..(keep.len() + 1).saturating_sub(p.d) {
                freqs[t.hash(&pad[j..])] = 0;
            }
            let mut seg = vec![0; freqs.len()];
            Ok(t.build(size, p.k, &mut freqs, &mut seg))
        })
        .collect()
}

/// Builds content for each candidate from the first 75% of the samples, and scores it on the rest
/// with `score(content, test, level)` at each level from 0 to `o.levels - 1`. It returns for each
/// level the content and parameters that score least. zstd scores with its dictionary size plus
/// the zstd-compressed size of each test sample. Ties go to the first candidate, in zstd's order:
/// d, then k, ascending. The number of workers doesn't change the result.
///
/// Memory: as [`candidates`] of the first 75%.
pub(super) fn optimize(
    data: &[u8],
    lens: &[usize],
    size: usize,
    o: &OptimizeParams,
    score: impl Fn(&[u8], &[&[u8]], usize) -> i64 + Sync,
) -> Result<Vec<(Vec<u8>, Params)>, Error> {
    let n = lens.len() * 3 / 4;
    let (train, mut rest) = data.split_at(lens[..n].iter().sum());
    let test: Vec<&[u8]> = lens[n..]
        .iter()
        .map(|&len| {
            let (s, r) = rest.split_at(len);
            rest = r;
            s
        })
        .collect();
    let cands = candidates(train, &lens[..n], size, o)?;
    let levels = o.levels.max(1);
    let next = AtomicUsize::new(0);
    let work = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some((content, _)) = cands.get(i) else {
                return done;
            };
            let scores: Vec<i64> = (0..levels).map(|l| score(content, &test, l)).collect();
            done.push((i, scores));
        }
    };
    let mut done: Vec<_> = thread::scope(|s| {
        let workers: Vec<_> = (0..o.workers.clamp(1, cands.len()))
            .map(|_| s.spawn(work))
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    done.sort_unstable_by_key(|c| c.0);
    let mut best: Vec<Option<(i64, usize)>> = vec![None; levels];
    for (i, scores) in done {
        for (b, s) in best.iter_mut().zip(scores) {
            if b.is_none_or(|b| s < b.0) {
                *b = Some((s, i));
            }
        }
    }
    Ok(best
        .into_iter()
        .map(|b| cands[b.expect("a candidate for each level").1].clone())
        .collect())
}

/// Returns the content that fastCover selects from the samples with each candidate that
/// [`optimize`] tries, with the candidate, in its order. `o.levels` is not used. `o.workers`
/// contents are built at once (Go `Candidates`).
///
/// Memory: the d-mer counts of the samples, a copy of those and the window counts per worker, and
/// the contents of all candidates.
pub(super) fn candidates(
    data: &[u8],
    lens: &[usize],
    size: usize,
    o: &OptimizeParams,
) -> Result<Vec<(Vec<u8>, Params)>, Error> {
    let (d_min, d_max) = o.d.map_or((6, 8), |d| (d, d));
    let (k_min, k_max) = o.k.map_or((50, 2000), |k| (k, k));
    let step = ((k_max - k_min) / o.steps.max(1)).max(1);
    if data.len() < 8 {
        return Err(Error::Samples);
    }
    let mut all = Vec::new();
    for d in (d_min..=d_max).step_by(2) {
        let cands: Vec<Params> = (k_min..=k_max)
            .step_by(step)
            .map(|k| Params {
                k,
                d,
                f: o.f,
                accel: o.accel,
                per_sample: o.per_sample,
            })
            .filter(|p| p.check(size).is_ok())
            .collect();
        if cands.is_empty() {
            continue;
        }
        let t = Trainer::new(data, lens, &cands[0]);
        let next = AtomicUsize::new(0);
        let work = || {
            let (mut freqs, mut seg) = (vec![0; t.freqs.len()], vec![0; t.freqs.len()]);
            let mut done = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(c) = cands.get(i) else { return done };
                freqs.copy_from_slice(&t.freqs);
                done.push((i, t.build(size, c.k, &mut freqs, &mut seg)));
            }
        };
        let mut done: Vec<_> = thread::scope(|s| {
            let workers: Vec<_> = (0..o.workers.clamp(1, cands.len()))
                .map(|_| s.spawn(work))
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().unwrap())
                .collect()
        });
        done.sort_unstable_by_key(|c| c.0);
        all.extend(done.into_iter().map(|(i, content)| (content, cands[i])));
    }
    if all.is_empty() {
        return Err(Error::Params);
    }
    Ok(all)
}

/// The training data and its d-mer counts for one d.
struct Trainer<'a> {
    /// The training samples, concatenated.
    data: &'a [u8],
    /// D-mer positions in data. zstd reads 8 bytes at each, also for d = 6.
    dmers: usize,
    d: usize,
    f: u32,
    /// D-mer occurrences in the samples, by hash.
    freqs: Vec<u32>,
}

impl<'a> Trainer<'a> {
    /// Counts the d-mers of the samples in data with the d, f, accel and per_sample of p.
    fn new(data: &'a [u8], lens: &[usize], p: &Params) -> Self {
        debug_assert_eq!(lens.iter().sum::<usize>(), data.len());
        let mut t = Trainer {
            data,
            dmers: data.len() - 7,
            d: p.d,
            f: p.f,
            freqs: vec![0; 1 << p.f],
        };
        // The number, from 1, of the last sample that counted each d-mer.
        let mut last = p.per_sample.then(|| vec![0u32; t.freqs.len()]);
        let mut s = data;
        for (n, &len) in lens.iter().enumerate() {
            let id = (n + 1) as u32;
            // D-mers across sample ends aren't counted, but zstd still scores them by their hash's count.
            for i in (0..len.saturating_sub(7)).step_by(p.accel) {
                let h = t.hash(&s[i..]);
                if let Some(last) = &mut last {
                    if last[h] == id {
                        continue;
                    }
                    last[h] = id;
                }
                // zstd takes less than 4 GiB of samples, so its counts can't wrap. Larger trainings
                // saturate them.
                t.freqs[h] = t.freqs[h].saturating_add(1);
            }
            s = &s[len..];
        }
        t
    }

    /// zstd's `ZSTD_hash6Ptr` or `ZSTD_hash8Ptr`, so the counts collide as in zstd.
    fn hash(&self, b: &[u8]) -> usize {
        let v = u64::from_le_bytes(b[..8].try_into().unwrap());
        let v = if self.d == 6 {
            (v << 16).wrapping_mul(227_718_039_650_203)
        } else {
            v.wrapping_mul(0xCF1B_BCDC_B7A5_6463)
        };
        (v >> (64 - self.f)) as usize
    }

    /// Fills a dictionary of size bytes from the back with the best segment of each epoch in turn,
    /// so the best segments are nearest to the data that follows the dictionary. It zeroes the
    /// counts of the d-mers it takes, so later segments add new d-mers.
    fn build(&self, size: usize, k: usize, freqs: &mut [u32], seg: &mut [u16]) -> Vec<u8> {
        let mut num = (size / k).max(1);
        let mut epoch_size = self.dmers / num;
        if epoch_size < 10 * k {
            epoch_size = (10 * k).min(self.dmers);
            num = self.dmers / epoch_size;
        }
        let mut dict = vec![0; size];
        let (mut tail, mut zeros, mut epoch) = (size, 0, 0);
        while tail > 0 {
            let begin = epoch * epoch_size;
            let (b, e, score) = self.segment(freqs, seg, begin, begin + epoch_size, k);
            epoch = (epoch + 1) % num;
            if score == 0 {
                // Other epochs may still hold d-mers with counts.
                zeros += 1;
                if zeros == 10 {
                    break;
                }
                continue;
            }
            zeros = 0;
            let n = (e - b + self.d - 1).min(tail);
            if n < self.d {
                break;
            }
            tail -= n;
            dict[tail..tail + n].copy_from_slice(&self.data[b..b + n]);
        }
        dict.drain(..tail);
        dict
    }

    /// Returns the d-mer positions `[b, e)` of the first window of at most k bytes in
    /// `[begin, end)` with the highest summed count of its distinct d-mer hashes, and zeroes those
    /// counts. seg counts the window's hashes; it is all zero between calls. Its counts wrap, as
    /// zstd's U16 do.
    fn segment(
        &self,
        freqs: &mut [u32],
        seg: &mut [u16],
        begin: usize,
        end: usize,
        k: usize,
    ) -> (usize, usize, u64) {
        let dmers = k - self.d + 1;
        // The counts of a window can add up to more than a u32 holds in samples of 4 GiB or more.
        let (mut score, mut best, mut b, mut e) = (0u64, 0, 0, 0);
        let mut lo = begin;
        for hi in begin..end {
            let h = self.hash(&self.data[hi..]);
            if seg[h] == 0 {
                score += u64::from(freqs[h]);
            }
            seg[h] = seg[h].wrapping_add(1);
            if hi + 1 - lo > dmers {
                let h = self.hash(&self.data[lo..]);
                seg[h] = seg[h].wrapping_sub(1);
                if seg[h] == 0 {
                    score -= u64::from(freqs[h]);
                }
                lo += 1;
            }
            if score > best {
                (b, e, best) = (lo, hi + 1, score);
            }
        }
        for p in lo..end {
            let h = self.hash(&self.data[p..]);
            seg[h] = seg[h].wrapping_sub(1);
        }
        for p in b..e {
            freqs[self.hash(&self.data[p..])] = 0;
        }
        (b, e, best)
    }
}
