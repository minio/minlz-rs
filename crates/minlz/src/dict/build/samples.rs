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

//! The samples of a build, as Go's `dict_build.go` takes them: those of the samples given, or of
//! the blocks of a stream, that fit in the memory of the build, spread evenly, and of them the test
//! samples. Integers pick them, so every platform picks the same.

use std::io;

use crate::pcg::Pcg;

/// The size of the samples of a stream: the first bytes of blocks. Later bytes find more in the
/// block itself, so a dictionary helps most at the start, and for the same reason stream samples
/// count strings once per block. In Go they gained as much as whole blocks, and more than shorter
/// starts of more blocks within the same memory (Go `dictBlockStart`).
pub(super) const BLOCK_START: u64 = 1 << 20;

/// The least that a sample or block of a stream counts against a budget. Each also takes about
/// 48 bytes to list and hold, so blocks of a few bytes would otherwise take many times the budget
/// before any are read (Go `dictPieceMin`).
pub(super) const PIECE_MIN: u64 = 64;

/// Reads bytes at any position, as [`DictBuilder::build_stream`](super::DictBuilder::build_stream)
/// reads a stream, several times.
///
/// Implemented for byte slices, `Vec<u8>` and [`std::fs::File`] (on Unix and Windows), and for
/// references, `Box`es and `Arc`s of them. On Windows, reading a `File` moves its cursor.
pub trait ReadAt {
    /// Fills `buf` with the bytes from `offset`, or returns an error, of the kind
    /// [`io::ErrorKind::UnexpectedEof`] if fewer bytes are there.
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()>;
}

impl ReadAt for [u8] {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        let src = usize::try_from(offset)
            .ok()
            .and_then(|off| self.get(off..)?.get(..buf.len()))
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        buf.copy_from_slice(src);
        Ok(())
    }
}

impl ReadAt for Vec<u8> {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        self.as_slice().read_exact_at(buf, offset)
    }
}

impl<T: ReadAt + ?Sized> ReadAt for &T {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        (**self).read_exact_at(buf, offset)
    }
}

// Now or never for Box: users may implement ReadAt for Box<TheirType>, which a later blanket
// impl would conflict with.
impl<T: ReadAt + ?Sized> ReadAt for Box<T> {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        (**self).read_exact_at(buf, offset)
    }
}

impl<T: ReadAt + ?Sized> ReadAt for std::sync::Arc<T> {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        (**self).read_exact_at(buf, offset)
    }
}

#[cfg(unix)]
impl ReadAt for std::fs::File {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(self, buf, offset)
    }
}

#[cfg(windows)]
impl ReadAt for std::fs::File {
    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            match self.seek_read(buf, offset) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// Returns the size of samples.
pub(super) fn bytes(samples: &[&[u8]]) -> u64 {
    samples.iter().map(|s| s.len() as u64).sum()
}

/// Returns the samples spread evenly over `ss` that hold at most `budget` bytes, or all of `ss` if
/// it holds no more. Where that takes fewer than the 2 samples a build needs, it returns those that
/// fit, in their order (Go `dictSpread`).
pub(super) fn spread<'a>(ss: &[&'a [u8]], budget: u64) -> Vec<&'a [u8]> {
    let total = bytes(ss);
    if total <= budget {
        return ss.to_vec();
    }
    let (mut seen, mut taken) = (0, 0);
    let mut out = Vec::new();
    for s in ss {
        let n = s.len() as u64;
        seen += n;
        if take(seen, taken + n, budget, total) {
            out.push(*s);
            taken += n;
        }
    }
    if out.len() >= 2 {
        return out;
    }
    // Samples of uneven sizes: small ones are passed before the budget's share allows them, and
    // large ones don't fit.
    out.clear();
    taken = 0;
    for s in ss {
        if taken + s.len() as u64 <= budget {
            out.push(*s);
            taken += s.len() as u64;
        }
    }
    out
}

/// Reports whether a sample is taken that brings the bytes taken to `taken`, after `seen` bytes of
/// the `total`: while the bytes taken stay within the budget's share of the bytes seen, which
/// spreads the samples evenly. `seen` is at most `total` (Go `dictTake`).
pub(super) fn take(seen: u64, taken: u64, budget: u64, total: u64) -> bool {
    u128::from(taken) <= u128::from(seen) * u128::from(budget) / u128::from(total)
}

/// A sample of a stream: `n` bytes from `off` (Go `dictPiece`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Piece {
    pub(super) off: u64,
    pub(super) n: u64,
}

/// Returns the samples of a stream of `size` bytes: the first `n` bytes of each block of `step`
/// bytes, `n <= step`. If they hold more than `budget` bytes, pieces spread evenly over the stream
/// are taken (Go `dictPieces`).
pub(super) fn pieces(size: u64, step: u64, n: u64, budget: u64) -> Vec<Piece> {
    let (blocks, last) = (size / step, n.min(size % step));
    let total = blocks * n + last;
    // Whether block i of n bytes would be taken next. As the bytes seen only grow, it holds from
    // the next block taken on, so a search finds that block, in steps that double and then halve:
    // streams can have many more blocks than the budget takes, and with a budget that takes them
    // all, the search takes one step for each.
    let next = |i: u64, taken: u64| take((i + 1) * n, taken + n, budget, total);
    let (mut out, mut taken, mut i) = (Vec::new(), 0, 0);
    loop {
        let (mut lo, mut hi, mut d) = (i, i, 1u64);
        while hi < blocks && !next(hi, taken) {
            (lo, hi) = (hi + 1, hi + d.min(blocks - hi));
            d = d.saturating_mul(2);
        }
        while lo < hi {
            let m = lo + (hi - lo) / 2;
            if next(m, taken) {
                hi = m;
            } else {
                lo = m + 1;
            }
        }
        if lo == blocks {
            break;
        }
        taken += n;
        out.push(Piece { off: lo * step, n });
        i = lo + 1;
    }
    if last > 0 && take(total, taken + last, budget, total) {
        out.push(Piece {
            off: blocks * step,
            n: last,
        });
    }
    out
}

/// Returns the budget of [`pieces`] that counts pieces of `n` bytes as [`PIECE_MIN`] bytes if they
/// are smaller. Larger pieces keep `budget`, and so the same samples (Go `dictPieceBudget`).
pub(super) fn piece_budget(budget: u64, n: u64) -> u64 {
    if n >= PIECE_MIN {
        budget
    } else {
        budget / PIECE_MIN * n
    }
}

/// Moves a quarter of the samples, rounded up, to the end, where builds take them as the test
/// samples, keeping the order within each part. A generator with a fixed seed picks them, so
/// samples in any order test fairly, and the same samples in the same order give the same
/// dictionaries. Of 3 or more, the last sample stays for training: the last block of a stream is
/// often short. Of 2, it is the test sample, so that the other, whole block trains (Go
/// `dictTestLast`, a partial Fisher-Yates shuffle on Go's PCG).
pub(super) fn test_last<T>(samples: Vec<T>) -> Vec<T> {
    let n = samples.len();
    let mut idx: Vec<usize> = (0..n.saturating_sub(1)).collect();
    if n == 2 {
        idx[0] = 1;
    }
    let mut rng = Pcg::new(1, 2);
    let mut is_test = vec![false; n];
    for j in 0..(n - n * 3 / 4).min(idx.len()) {
        let k = j + (rng.uint64() % (idx.len() - j) as u64) as usize;
        idx.swap(j, k);
        is_test[idx[j]] = true;
    }
    let (test, train): (Vec<_>, Vec<_>) = samples.into_iter().zip(is_test).partition(|s| s.1);
    train.into_iter().chain(test).map(|s| s.0).collect()
}

/// Reads the samples of the stream of `size` bytes in `r` with blocks of `block` bytes: the first
/// [`BLOCK_START`] bytes of blocks spread evenly over it, at most `budget` bytes (see
/// [`piece_budget`]), with `test` the test samples, a quarter, at the end. They are read into one
/// buffer, in order, which the build trains on without a copy. It returns the buffer, the size of
/// each sample, and where they are (Go `dictStreamSamples`).
pub(super) fn stream_samples<R: ReadAt + ?Sized>(
    r: &R,
    size: u64,
    block: u64,
    budget: u64,
    test: bool,
) -> io::Result<(Vec<u8>, Vec<usize>, Vec<Piece>)> {
    let n = BLOCK_START.min(block);
    let mut pieces = pieces(size, block, n, piece_budget(budget, n));
    if test {
        pieces = test_last(pieces);
    }
    let total = pieces.iter().map(|p| p.n).sum::<u64>();
    if total > isize::MAX as u64 {
        return Err(super::invalid(
            "minlz: samples too large for this platform".into(),
        ));
    }
    let mut buf = vec![0; total as usize];
    let lens: Vec<usize> = pieces.iter().map(|p| p.n as usize).collect();
    let mut at = 0;
    for (p, &n) in pieces.iter().zip(&lens) {
        r.read_exact_at(&mut buf[at..at + n], p.off)?;
        at += n;
    }
    Ok((buf, lens, pieces))
}
