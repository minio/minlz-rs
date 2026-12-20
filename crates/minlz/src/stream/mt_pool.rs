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

//! Tiny buffer pool used by [`super::MtWriter`] and the parallel
//! decoder.  Mirrors Go's `sync.Pool` of `[]byte` on `writer.go`.
//!
//! The pool holds up to `max_items` allocated `Vec<u8>`, as they were
//! released.  `acquire` either pops one, cleared, or allocates a fresh
//! `Vec` with the requested capacity hint.  [`BufferPool::reuse`] pops one
//! with its length and bytes, so a buffer the caller overwrites resizes
//! without zeroing it again.  `release` pushes a vec back if there's room,
//! otherwise drops it.
//!
//! Bounded to keep memory steady; one pool is sized to
//! `concurrency + 1` per the MT plan ("one extra in-flight block").
//!
//! The pool also holds other buffers, such as the decode buffers of the
//! parallel decoder, which keep the content of a dictionary.

use std::sync::Mutex;

/// The most buffer memory a reader keeps from decode_concurrent and append_to for its next call
/// (Go `keepBufMax`).
pub(super) const KEEP_BUF_MAX: usize = 64 << 20;

/// A buffer a [`BufferPool`] holds.
pub(super) trait Pooled {
    /// A new buffer of at least `n` bytes capacity.
    fn with_capacity(n: usize) -> Self;

    /// The memory the buffer holds.
    fn capacity(&self) -> usize;
}

impl Pooled for Vec<u8> {
    fn with_capacity(n: usize) -> Self {
        Vec::with_capacity(n)
    }

    fn capacity(&self) -> usize {
        Vec::capacity(self)
    }
}

/// Keeps the buffers of `a` and `b` that hold memory, alternately, up to [`KEEP_BUF_MAX`] bytes
/// (Go `keepBufs`).
pub(super) fn keep_bufs<A: Pooled, B: Pooled>(a: Vec<A>, b: Vec<B>) -> (Vec<A>, Vec<B>) {
    let (mut ka, mut kb, mut total) = (Vec::new(), Vec::new(), 0);
    let mut keep = |n: usize| {
        let ok = n > 0 && total + n <= KEEP_BUF_MAX;
        total += if ok { n } else { 0 };
        ok
    };
    let (mut a, mut b) = (a.into_iter(), b.into_iter());
    loop {
        let (x, y) = (a.next(), b.next());
        if x.is_none() && y.is_none() {
            return (ka, kb);
        }
        ka.extend(x.filter(|x| keep(x.capacity())));
        kb.extend(y.filter(|y| keep(y.capacity())));
    }
}

pub(super) struct BufferPool<T = Vec<u8>> {
    inner: Mutex<Vec<T>>,
    max_items: usize,
    cap_hint: usize,
}

impl BufferPool {
    /// Pop a recycled buffer or allocate a fresh one of at least
    /// `cap_hint` bytes capacity.  Returns an empty `Vec`.
    pub(super) fn acquire(&self) -> Vec<u8> {
        let mut buf = self.reuse();
        buf.clear();
        buf
    }
}

impl<T: Pooled> BufferPool<T> {
    pub(super) fn new(max_items: usize, cap_hint: usize) -> Self {
        Self {
            inner: Mutex::new(Vec::with_capacity(max_items)),
            max_items,
            cap_hint,
        }
    }

    /// [`acquire`](Self::acquire), but a recycled buffer keeps the length and
    /// bytes it was released with.
    pub(super) fn reuse(&self) -> T {
        // `lock().unwrap()` only panics if another thread panicked while
        // holding this lock; that propagates a pre-existing worker panic
        // rather than introducing a new failure mode.
        if let Some(buf) = self.inner.lock().unwrap().pop() {
            return buf;
        }
        T::with_capacity(self.cap_hint)
    }

    /// Takes the buffers the pool holds.
    pub(super) fn take(&self) -> Vec<T> {
        std::mem::take(&mut *self.inner.lock().unwrap())
    }

    /// Return a buffer to the pool.  If the pool is full, the buffer is
    /// dropped.
    pub(super) fn release(&self, buf: T) {
        // Lock poison only propagates a prior worker panic (see `acquire`).
        let mut guard = self.inner.lock().unwrap();
        if guard.len() < self.max_items {
            guard.push(buf);
        }
    }
}
