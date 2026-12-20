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

//! Concurrent decode straight into memory: [`append_decompressed`] and [`Reader::append_to`]
//! (Go `reader_concurrent.go`).
//!
//! The outputs of blocks are regions of the spare capacity of `dst`, which threads decode into
//! at once. `dst` can only grow while no thread holds a region, so [`Reader::append_to`] decodes
//! in batches, one for each size `dst` grows to.

use std::collections::HashSet;
use std::io::{self, Read};
use std::mem::{self, MaybeUninit};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Mutex, PoisonError};
use std::thread;

use crate::dict::Dict;

use super::error::{Error, Result};
use super::format::{
    CHECKSUM_SIZE, CHUNK_HEADER_SIZE, CHUNK_TYPE_DICT, CHUNK_TYPE_DICT_ID, CHUNK_TYPE_EOF,
    CHUNK_TYPE_MINLZ_COMPRESSED_DATA, CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC,
    CHUNK_TYPE_MINLZ_SIMD, CHUNK_TYPE_STREAM_IDENTIFIER, CHUNK_TYPE_UNCOMPRESSED_DATA,
    MAX_NON_SKIPPABLE_CHUNK, non_skippable, read_chunk_len, read_u32_le,
};
use super::mt_pool::{KEEP_BUF_MAX, keep_bufs};
use super::reader::{
    DecBuf, ReadOutcome, Reader, ReaderBuilder, block_dict, check_minlz_crc, decode_minlz_block_to,
    decode_simd_chunk, minlz_chunk_header, read_exact_or_corrupt, read_full_or_eof,
    read_uncompressed, simd_chunk_block,
};

/// A data chunk that [`Reader::next_block`] read, for any thread to decode (Go `concBlock`).
pub(super) struct Block<B> {
    /// The chunk type.
    typ: u8,
    /// The block type, of a MinLZ or SIMD chunk.
    btyp: u8,
    checksum: u32,
    /// The decoded size.
    pub(super) n: usize,
    /// The payload of a MinLZ or SIMD chunk, or the data of an uncompressed chunk, which the
    /// source holds until the caller reads it.
    src: Option<B>,
    /// The length of the header of a MinLZ block, or the offset of the block in a SIMD chunk.
    at: usize,
    /// The dictionary the block uses.
    pub(super) dict: Option<Dict>,
    /// The offset of the output.
    off: usize,
}

impl<R: Read> Reader<R> {
    /// Reads chunks up to the next data chunk, checking them as `read` does, and returns it, or
    /// `None` at the end of the input (Go `nextBlock`). `payload` reads the `n` bytes of the
    /// payload of a MinLZ or SIMD chunk from the source; the data of an uncompressed chunk is left
    /// there.
    pub(super) fn next_block<B: AsRef<[u8]>>(
        &mut self,
        mut payload: impl FnMut(&mut R, usize) -> io::Result<B>,
    ) -> io::Result<Option<Block<B>>> {
        loop {
            let mut hdr = [0u8; CHUNK_HEADER_SIZE];
            if let ReadOutcome::Eof = read_full_or_eof(&mut self.r, &mut hdr, !self.expect_eof)? {
                return Ok(None);
            }
            let (t, n) = (hdr[0], read_chunk_len(&hdr[1..]));
            if !self.header_read {
                if t == CHUNK_TYPE_STREAM_IDENTIFIER {
                    self.header_read = true;
                } else if t != CHUNK_TYPE_EOF && (!self.started || non_skippable(t)) {
                    return Err(Error::Corrupt.into());
                }
                self.started = true;
            }
            self.dict_chunk(t)?;
            let mut b = Block {
                typ: t,
                btyp: 0,
                checksum: 0,
                n: 0,
                src: None,
                at: 0,
                dict: None,
                off: 0,
            };
            match t {
                CHUNK_TYPE_MINLZ_COMPRESSED_DATA | CHUNK_TYPE_MINLZ_COMPRESSED_DATA_COMP_CRC => {
                    if n < CHECKSUM_SIZE || n > self.max_buf_size() {
                        return Err(Error::Corrupt.into());
                    }
                    let src = payload(&mut self.r, n)?;
                    let (checksum, body) = src.as_ref().split_at(CHECKSUM_SIZE);
                    let (dlen, hdr, typ) = minlz_chunk_header(body)?;
                    if dlen > self.max_block {
                        return Err(Error::TooLarge.into());
                    }
                    b.dict = block_dict(self.dict.as_ref(), typ, dlen, self.max_block)?.cloned();
                    if dlen == 0 || dlen < body.len() - hdr {
                        return Err(Error::Corrupt.into());
                    }
                    (b.btyp, b.checksum, b.n, b.at) = (typ, read_u32_le(checksum), dlen, hdr);
                    b.src = Some(src);
                }
                CHUNK_TYPE_MINLZ_SIMD => {
                    if !self.simd || n > self.max_buf_size() {
                        return Err(Error::Corrupt.into());
                    }
                    let src = payload(&mut self.r, n)?;
                    let (dlen, typ, block) = simd_chunk_block(src.as_ref(), self.max_block)?;
                    b.dict = block_dict(self.dict.as_ref(), typ, dlen, self.max_block)?.cloned();
                    (b.btyp, b.n, b.at) = (typ, dlen, n - block.len());
                    b.src = Some(src);
                }
                CHUNK_TYPE_UNCOMPRESSED_DATA => {
                    if n < CHECKSUM_SIZE || n > self.max_buf_size() {
                        return Err(Error::Corrupt.into());
                    }
                    b.n = n - CHECKSUM_SIZE;
                    if b.n > self.max_block {
                        return Err(Error::TooLarge.into());
                    }
                    let mut c = [0; CHECKSUM_SIZE];
                    read_exact_or_corrupt(&mut self.r, &mut c)?;
                    b.checksum = read_u32_le(&c);
                }
                CHUNK_TYPE_EOF => {
                    self.handle_eof_chunk(n)?;
                    continue;
                }
                CHUNK_TYPE_STREAM_IDENTIFIER => {
                    self.handle_stream_identifier(n)?;
                    continue;
                }
                CHUNK_TYPE_DICT | CHUNK_TYPE_DICT_ID => {
                    self.read_dict(t, n)?;
                    continue;
                }
                t if t <= MAX_NON_SKIPPABLE_CHUNK => return Err(Error::Unsupported.into()),
                _ => {
                    self.handle_skippable(t, n)?;
                    continue;
                }
            }
            self.block_start += b.n as u64;
            return Ok(Some(b));
        }
    }
}

impl<B: AsRef<[u8]>> Block<B> {
    /// Decodes the block to `dst`, which has its decoded size, and checks its checksum unless
    /// `ignore_crc` (Go `concBlock.decode`). A SIMD block that uses a dictionary decodes in `db`,
    /// after the content, and is copied to `dst`: with the content in place, SIMD blocks decode
    /// slower.
    fn decode(&self, dst: &mut [u8], ignore_crc: bool, db: &mut DecBuf) -> Result<()> {
        let mut src = self.src.as_ref().map_or(&[][..], AsRef::as_ref);
        match (self.typ, &self.dict) {
            (CHUNK_TYPE_UNCOMPRESSED_DATA, _) => {
                read_uncompressed(&mut src, dst, self.checksum, ignore_crc)
            }
            (CHUNK_TYPE_MINLZ_SIMD, None) => {
                decode_simd_chunk(dst, src, &src[self.at..], None, self.btyp, ignore_crc)
            }
            (CHUNK_TYPE_MINLZ_SIMD, Some(d)) => {
                db.room(self.n, Some(d), d.content_size() + self.n);
                let out = db.with_content_mut(self.n);
                decode_simd_chunk(out, src, &src[self.at..], Some(d), self.btyp, ignore_crc)?;
                dst.copy_from_slice(db);
                Ok(())
            }
            _ => {
                let body = &src[CHECKSUM_SIZE..];
                decode_minlz_block_to(dst, body, self.btyp, self.at, self.dict.as_ref())?;
                if ignore_crc {
                    return Ok(());
                }
                check_minlz_crc(self.typ, self.checksum, &body[self.at..], dst)
            }
        }
    }
}

/// Zeroes `b`, the region of an output in the spare capacity of `dst`, for the decoders, which
/// take initialised bytes.
fn zeroed(b: &mut [MaybeUninit<u8>]) -> &mut [u8] {
    b.fill(MaybeUninit::new(0));
    // SAFETY: every byte was just written, and `MaybeUninit<u8>` has the layout of `u8`.
    unsafe { &mut *(b as *mut [MaybeUninit<u8>] as *mut [u8]) }
}

/// The most output that `dst` can take after `start` bytes: `max`, and what a `Vec` can hold.
fn output_limit(start: usize, max: Option<usize>) -> usize {
    (isize::MAX as usize - start).min(max.unwrap_or(usize::MAX))
}

/// Takes `n` bytes from the front of the input `s` of [`append_decompressed`], whose payloads
/// are not copied.
fn take<'a>(s: &mut &'a [u8], n: usize) -> io::Result<&'a [u8]> {
    if s.len() < n {
        *s = &[];
        return Err(Error::Corrupt.into());
    }
    let (b, rest) = s.split_at(n);
    *s = rest;
    Ok(b)
}

/// Decodes the stream in `src` and appends the output to `dst` (Go `AppendDecompressed`).
///
/// It reads the size of every block first and grows `dst` once to hold all of them, then decodes
/// the blocks concurrently straight into `dst`, on up to `threads` threads, `0` for the host's
/// available parallelism; one thread decodes on the calling thread, also where none can be
/// spawned, as on wasm32-wasip1. Blocks keep the dictionaries of their streams until they are
/// decoded: where those of the blocks read would take more than 64 MiB, these blocks are decoded
/// before it reads on, and `dst` grows again for the blocks after them. `builder` sets the
/// options of the reader it reads `src` with.
///
/// A chunk of a few bytes can decode to 8 MiB, and `dst` grows for the blocks read before any of
/// them decodes, where a failed allocation aborts: use `max` for untrusted input.
///
/// # Errors
/// The errors of [`ReaderBuilder::build`] and of reading the stream, and [`Error::TooLarge`] if
/// the output would be larger than `max` bytes. On an error, `dst` holds every block before the
/// one that failed.
///
/// # Example
///
/// ```
/// use std::io::Write;
///
/// use minlz::stream::{ReaderBuilder, Writer, append_decompressed};
///
/// let mut w = Writer::new(Vec::new());
/// w.write_all(b"hello, hello, hello")?;
/// let stream = w.finish()?;
///
/// let mut out = b"> ".to_vec();
/// append_decompressed(&mut out, &stream, Some(1 << 20), 0, ReaderBuilder::new())?;
/// assert_eq!(out, b"> hello, hello, hello");
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn append_decompressed(
    dst: &mut Vec<u8>,
    src: &[u8],
    max: Option<usize>,
    threads: usize,
    builder: ReaderBuilder,
) -> io::Result<()> {
    let mut r = builder.build(src)?;
    let threads = super::worker_count(threads);
    let (start, mut total) = (dst.len(), 0);
    let limit = output_limit(start, max);
    let mut blocks = Vec::new();
    // The dictionaries of the blocks read since the last decode, which take `held` bytes.
    let (mut dicts, mut held) = (HashSet::new(), 0);
    let walk = loop {
        let mut b = match r.next_block(take) {
            Ok(Some(b)) => b,
            Ok(None) => break Ok(()),
            Err(e) => break Err(e),
        };
        if b.src.is_none() {
            match take(&mut r.r, b.n) {
                Ok(s) => b.src = Some(s),
                Err(e) => break Err(e),
            }
        }
        if b.n > limit - total {
            break Err(Error::TooLarge.into());
        }
        if let Some(d) = b.dict.as_ref().filter(|d| !dicts.contains(&d.tag())) {
            // Many streams with dictionaries of their own would hold all of them until the
            // blocks decode.
            let n = d.held();
            if held + n > KEEP_BUF_MAX && !blocks.is_empty() {
                #[cfg(test)]
                tests::BATCHES.with(|b| b.borrow_mut().push(held));
                decode_blocks(dst, start, total, &mut blocks, threads, r.ignore_crc)?;
                (dicts, held) = (HashSet::new(), 0);
            }
            dicts.insert(d.tag());
            held += n;
        }
        b.off = total;
        total += b.n;
        blocks.push(b);
    };
    #[cfg(test)]
    tests::BATCHES.with(|b| b.borrow_mut().push(held));
    decode_blocks(dst, start, total, &mut blocks, threads, r.ignore_crc)?;
    walk
}

/// Decodes `blocks`, the blocks up to `dst[start + total]` that `dst` doesn't hold yet, on up to
/// `threads` threads, and clears them. On an error, `dst` ends before the block that failed.
fn decode_blocks(
    dst: &mut Vec<u8>,
    start: usize,
    total: usize,
    blocks: &mut Vec<Block<&[u8]>>,
    threads: usize,
    ignore_crc: bool,
) -> io::Result<()> {
    let n = start + total - dst.len();
    dst.reserve(n);
    let mut rest = &mut dst.spare_capacity_mut()[..n];
    let mut jobs = Vec::with_capacity(blocks.len());
    for b in blocks.iter() {
        let (out, tail) = mem::take(&mut rest).split_at_mut(b.n);
        jobs.push((b, out));
        rest = tail;
    }
    // The jobs not taken yet, and the first block that failed, with its error.
    let state = Mutex::new((jobs.into_iter().enumerate(), None));
    let work = || {
        let mut db = DecBuf::default();
        loop {
            let (i, (b, out)) = {
                let mut s = state.lock().unwrap_or_else(PoisonError::into_inner);
                // The jobs not taken are after the one that failed.
                if s.1.is_some() {
                    return;
                }
                let Some(job) = s.0.next() else { return };
                job
            };
            if let Err(e) = b.decode(zeroed(out), ignore_crc, &mut db) {
                let mut s = state.lock().unwrap_or_else(PoisonError::into_inner);
                if s.1.as_ref().is_none_or(|&(f, _)| i < f) {
                    s.1 = Some((i, e));
                }
            }
        }
    };
    let workers = threads.min(blocks.len());
    if workers > 1 {
        thread::scope(|s| {
            for _ in 1..workers {
                s.spawn(work);
            }
            work();
        });
    } else {
        work();
    }
    let failed = state.into_inner().unwrap_or_else(PoisonError::into_inner).1;
    let end = failed.as_ref().map_or(total, |&(i, _)| blocks[i].off);
    // SAFETY: every block was taken and zeroed before it decoded, unless one before it failed,
    // so the bytes up to the output of the first block that failed, or all, are initialised.
    unsafe { dst.set_len(start + end) };
    blocks.clear();
    failed.map_or(Ok(()), |(_, e)| Err(e))
}

/// A block for a thread of [`append_to`] to decode into `out`, the `seq`th block of the call.
struct Job<'a> {
    b: Block<Vec<u8>>,
    out: &'a mut [MaybeUninit<u8>],
    seq: usize,
}

/// The first block of [`append_to`] that failed to decode: its number, offset and error.
type Failed = Mutex<Option<(usize, usize, io::Error)>>;

impl<R: Read> Reader<R> {
    /// [`next_block`](Self::next_block) for [`append_to`], which reads payloads into buffers from
    /// `free`, and fails with [`Error::TooLarge`] at a block of more output than `limit` after
    /// `off`, whose buffer goes to `back`.
    fn next_append(
        &mut self,
        free: &Receiver<Vec<u8>>,
        back: &SyncSender<Vec<u8>>,
        off: usize,
        limit: usize,
    ) -> io::Result<Option<Block<Vec<u8>>>> {
        let b = self.next_block(|r, n| {
            let mut b = free.recv().unwrap_or_default();
            b.resize(n, 0);
            read_exact_or_corrupt(r, &mut b)?;
            Ok(b)
        })?;
        match b {
            Some(b) if b.n > limit - off => {
                if let Some(s) = b.src {
                    let _ = back.try_send(s);
                }
                Err(Error::TooLarge.into())
            }
            b => Ok(b),
        }
    }
}

/// Decodes the rest of the stream of `r` and appends it to `dst`, on `threads` threads, as
/// [`Reader::append_to`] says (Go `AppendTo`).
pub(super) fn append_to<R: Read>(
    r: &mut Reader<R>,
    dst: &mut Vec<u8>,
    max: Option<usize>,
    threads: usize,
) -> io::Result<()> {
    let (start, mut off, mut seq) = (dst.len(), 0, 0);
    let limit = output_limit(start, max);
    let ignore_crc = r.ignore_crc;
    // One more input buffer than threads, so the source is read ahead by one block.
    let (back, free) = mpsc::sync_channel(threads + 1);
    let mut kept = mem::take(&mut r.dc_in).into_iter();
    for _ in 0..=threads {
        let _ = back.send(kept.next().unwrap_or_default());
    }
    // The buffers of SIMD blocks that use a dictionary, one per thread, are the output buffers
    // of decode_concurrent.
    let mut outs = mem::take(&mut r.dc_out);
    let mut dbs: Vec<DecBuf> = outs.drain(..threads.min(outs.len())).collect();
    dbs.resize_with(threads, DecBuf::default);
    let (failed, stop): (Failed, _) = (Mutex::new(None), AtomicBool::new(false));
    let mut next = r.next_append(&free, &back, off, limit);
    let res = loop {
        let mut b = match next {
            Ok(Some(b)) => b,
            Ok(None) => break Ok(()),
            Err(e) => break Err(e),
        };
        dst.reserve(b.n);
        let (jobs_tx, jobs) = mpsc::sync_channel(threads);
        let jobs = Mutex::new(jobs);
        // A batch, in the spare capacity of `dst`, until a block needs more room.
        next = thread::scope(|s| {
            // Dropped before the scope joins the threads, which then end.
            let jobs_tx = jobs_tx;
            let mut rest = dst.spare_capacity_mut();
            let mut dbs = dbs.iter_mut();
            loop {
                if b.n > rest.len() {
                    return Ok(Some(b));
                }
                let (out, tail) = mem::take(&mut rest).split_at_mut(b.n);
                rest = tail;
                let n = b.n;
                if b.src.is_none() {
                    // The data of an uncompressed chunk, read straight into `dst`.
                    read_uncompressed(&mut r.r, zeroed(out), b.checksum, ignore_crc)?;
                } else {
                    if let Some(db) = dbs.next() {
                        let (jobs, back) = (&jobs, &back);
                        let (failed, stop) = (&failed, &stop);
                        s.spawn(move || work(jobs, db, back, failed, stop, ignore_crc));
                    }
                    b.off = off;
                    let _ = jobs_tx.send(Job { b, out, seq });
                }
                (off, seq) = (off + n, seq + 1);
                if stop.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                match r.next_append(&free, &back, off, limit)? {
                    Some(nb) => b = nb,
                    None => return Ok(None),
                }
            }
        });
        drop(jobs);
        let f = failed.lock().unwrap_or_else(PoisonError::into_inner).take();
        let end = f.as_ref().map_or(off, |&(_, o, _)| o);
        // SAFETY: the blocks up to `off` were zeroed and written by this thread, or by the
        // threads of the scope, which took every job before they ended, and have ended.
        unsafe { dst.set_len(start + end) };
        if let Some((_, _, e)) = f {
            break Err(e);
        }
    };
    let ins = free.try_iter().collect();
    (r.dc_in, r.dc_out) = keep_bufs(ins, dbs.into_iter().chain(outs).collect());
    res
}

/// Decodes jobs of [`append_to`] until there are none, returns their input buffers to `back`,
/// and records the first that failed.
fn work(
    jobs: &Mutex<Receiver<Job<'_>>>,
    db: &mut DecBuf,
    back: &SyncSender<Vec<u8>>,
    failed: &Failed,
    stop: &AtomicBool,
    ignore_crc: bool,
) {
    loop {
        let Ok(Job { b, out, seq }) = jobs.lock().unwrap_or_else(PoisonError::into_inner).recv()
        else {
            return;
        };
        let res = b.decode(zeroed(out), ignore_crc, db);
        if let Some(src) = b.src {
            let _ = back.try_send(src);
        }
        if let Err(e) = res {
            let mut f = failed.lock().unwrap_or_else(PoisonError::into_inner);
            if f.as_ref().is_none_or(|&(s, _, _)| seq < s) {
                *f = Some((seq, b.off, e));
            }
            stop.store(true, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests;
