//! WebAssembly driver for MinLZ SIMD-block benchmarks and differential checks.
//!
//! Exported C functions drive the block codec over a list of (offset, length) blocks that live in
//! this module's linear memory. The JavaScript driver (`bench/wasm/run.mjs`) fills the source
//! buffer, times whole passes, and prints `METRIC` lines.
//!
//! Phases are separate so the driver can report them apart:
//! - `mlz_encode`: encode every block at a level, keeping the encodings and their index.
//! - `mlz_decode`: decode every stored encoding into one reused output buffer. The buffer keeps
//!   `len == decoded size` between blocks, the "pinned, no grow" pattern a worker uses.
//! - `mlz_decode_cold`: one pass in shuffled order, either into a fresh `Vec` per block (alloc +
//!   zero-fill + free) or into a reused `Vec` that is `clear()`ed (zero-fill only).
//! - `mlz_selftest`: differential checks, including the reference decoder and both CPU tiers.

use std::cell::RefCell;

use minlz::{Level, decode, decoded_len, encode};

fn level_of(v: i32) -> Option<Level> {
    Some(match v {
        // Classic (non-SIMD) blocks, for comparing the two formats on the same corpus.
        -1 => Level::SuperFast,
        1 => Level::Fastest,
        2 => Level::Balanced,
        3 => Level::Smallest,
        4 => Level::SuperFastSimd,
        5 => Level::FastestSimd,
        6 => Level::BalancedSimd,
        7 => Level::SmallestSimd,
        261 => Level::FastestSimdDelta,
        262 => Level::BalancedSimdDelta,
        _ => return None,
    })
}

#[derive(Default)]
struct State {
    src: Vec<u8>,
    /// (offset, length) pairs into `src`.
    desc: Vec<u32>,
    /// Every encoding of the last `mlz_encode` pass, back to back.
    store: Vec<u8>,
    /// (offset, length) pairs into `store`.
    index: Vec<u32>,
    enc: Vec<u8>,
    out: Vec<u8>,
    error: u32,
}

thread_local! {
    static ST: RefCell<State> = RefCell::new(State::default());
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R
where
    R: Default,
{
    ST.try_with(|s| f(&mut s.borrow_mut())).unwrap_or_default()
}

fn fail(s: &mut State, code: u32) -> usize {
    s.error = code;
    0
}

/// Allocates `n` zeroed bytes and returns them; freed with [`mlz_dealloc`].
#[unsafe(no_mangle)]
pub extern "C" fn mlz_alloc(n: usize) -> *mut u8 {
    let p = vec![0u8; n].into_boxed_slice();
    Box::into_raw(p).cast::<u8>()
}

/// # Safety
/// `p` and `n` must come from [`mlz_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mlz_dealloc(p: *mut u8, n: usize) {
    // SAFETY: the caller passes a pointer and length from mlz_alloc.
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)) });
}

/// Reserves `len` bytes of source buffer and returns its pointer; the driver fills it, then calls
/// [`mlz_src_commit`].
#[unsafe(no_mangle)]
pub extern "C" fn mlz_src_reserve(len: usize) -> *mut u8 {
    with(|s| {
        s.src = Vec::with_capacity(len);
        s.src.as_mut_ptr()
    })
}

/// Publishes the `len` source bytes the driver wrote after [`mlz_src_reserve`].
#[unsafe(no_mangle)]
pub extern "C" fn mlz_src_commit(len: usize) {
    with(|s| {
        assert!(len <= s.src.capacity());
        // SAFETY: the driver initialized the first len bytes through the pointer it got.
        unsafe { s.src.set_len(len) };
        s.src.shrink_to_fit();
    });
}

/// Copies the `n` (offset, length) pairs at `desc` into the state.
///
/// # Safety
/// `desc` must point to 2*n readable u32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mlz_set_desc(desc: *const u32, n: usize) {
    with(|s| {
        // SAFETY: the caller passes a buffer of 2*n u32 that outlives this call.
        let v = unsafe { std::slice::from_raw_parts(desc, 2 * n) };
        s.desc = v.to_vec();
        s.index.clear();
        s.store.clear();
        s.out.clear();
        s.error = 0;
    });
}

/// Encodes every block at `level` `reps` times, keeping the last pass's encodings and index.
/// Returns the encoded bytes.
#[unsafe(no_mangle)]
pub extern "C" fn mlz_encode(level: i32, reps: usize) -> usize {
    let Some(level) = level_of(level) else {
        return 0;
    };
    with(|s| {
        s.error = 0;
        let mut total = 0;
        for _ in 0..reps {
            s.store.clear();
            s.index.clear();
            for i in 0..s.desc.len() / 2 {
                let (off, len) = (s.desc[2 * i] as usize, s.desc[2 * i + 1] as usize);
                let src = &s.src[off..off + len];
                s.enc.clear();
                if encode(&mut s.enc, src, level).is_err() {
                    return fail(s, 1);
                }
                s.index.push(s.store.len() as u32);
                s.index.push(s.enc.len() as u32);
                s.store.extend_from_slice(&s.enc);
                total += s.enc.len();
            }
        }
        total
    })
}

/// Pointer to the encodings of the last [`mlz_encode`] pass.
#[unsafe(no_mangle)]
pub extern "C" fn mlz_store_ptr() -> *const u8 {
    with(|s| s.store.as_ptr())
}

/// `(offset, length)` pairs of the encodings of the last [`mlz_encode`] pass.
#[unsafe(no_mangle)]
pub extern "C" fn mlz_index_ptr() -> *const u32 {
    with(|s| s.index.as_ptr())
}

/// Decodes every stored encoding `reps` times into one reused buffer, which keeps its length
/// between blocks, so a decode neither allocates nor zero-fills. Returns the decoded bytes.
#[unsafe(no_mangle)]
pub extern "C" fn mlz_decode(reps: usize) -> usize {
    with(|s| {
        s.error = 0;
        let mut total = 0;
        for _ in 0..reps {
            for i in 0..s.index.len() / 2 {
                let (off, len) = (s.index[2 * i] as usize, s.index[2 * i + 1] as usize);
                let block = &s.store[off..off + len];
                let want = match decoded_len(block) {
                    Ok(n) => n,
                    Err(_) => return fail(s, 2),
                };
                // Pinned reuse: truncate is free, and decode's resize is then a no-op.
                s.out.truncate(want);
                if decode(&mut s.out, block).is_err() || s.out.len() != want {
                    return fail(s, 3);
                }
                total += want;
            }
        }
        total
    })
}

/// One shuffled pass over the encodings. `mode` 0 decodes into a fresh `Vec` per block (alloc,
/// zero-fill and free included), 1 into a reused `Vec` that is `clear()`ed (zero-fill only).
#[unsafe(no_mangle)]
pub extern "C" fn mlz_decode_cold(mode: u32) -> usize {
    with(|s| {
        s.error = 0;
        let n = s.index.len() / 2;
        let mut total = 0;
        let mut x = 0x9e37_79b9u32;
        let mut buf: Vec<u8> = Vec::new();
        // A shuffled order, so a pass is not a restart of the same sequence.
        for _ in 0..n {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let i = x as usize % n;
            let (off, len) = (s.index[2 * i] as usize, s.index[2 * i + 1] as usize);
            let block = &s.store[off..off + len];
            let want = match decoded_len(block) {
                Ok(n) => n,
                Err(_) => return fail(s, 4),
            };
            let mut dst: Vec<u8> = if mode == 0 {
                Vec::with_capacity(want)
            } else {
                buf.clear();
                std::mem::take(&mut buf)
            };
            if decode(&mut dst, block).is_err() || dst.len() != want {
                return fail(s, 5);
            }
            total += want;
            if mode != 0 {
                buf = dst;
            }
        }
        total
    })
}

/// The error code of the last phase: 0 when it succeeded.
#[unsafe(no_mangle)]
pub extern "C" fn mlz_error() -> u32 {
    with(|s| s.error)
}

/// The total bytes of the last [`mlz_encode`] pass's encodings (`which` 0), of the source blocks
/// (1), or their count (2).
#[unsafe(no_mangle)]
pub extern "C" fn mlz_totals(which: u32) -> usize {
    with(|s| match which {
        0 => s.store.len(),
        1 => s
            .desc
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[1] as usize)
            .sum(),
        _ => s.index.len() / 2,
    })
}

fn xorshift(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

/// Reports whether `b` is a SIMD block: tag 0, then a uvarint whose top byte is block type 1.
fn is_simd_block(b: &[u8]) -> bool {
    if b.len() < 2 || b[0] != 0 {
        return false;
    }
    let mut v = 0u64;
    for (i, &c) in b[1..].iter().enumerate().take(10) {
        v |= u64::from(c & 0x7f) << (7 * i);
        if c < 0x80 {
            return v >> 24 == 1;
        }
    }
    false
}

/// Round-trips `src` at `levels` on every usable CPU tier, compares against `src`, the reference
/// decoder, and against the encodings of the other tier. Returns 0 on success.
fn check_one(src: &[u8], levels: &[i32], code: u32) -> u32 {
    for lv in levels {
        let Some(level) = level_of(*lv) else {
            return code;
        };
        let mut enc = Vec::new();
        if encode(&mut enc, src, level).is_err() {
            return code;
        }
        // Reference decoder: a SIMD block must be a valid encoding of src.
        if is_simd_block(&enc) {
            match minlz::reference::decode_simd_block(&enc) {
                Ok(v) if v == src => {}
                Ok(_) => return code | 1 << 8,
                Err(_) => return code | 2 << 8,
            }
        }
        // Both CPU tiers decode the same bytes.
        for disable in [0u32, minlz::cpu::WASM_SIMD | minlz::cpu::PIVCO_WASM] {
            minlz::cpu::disable(disable);
            let mut out = Vec::new();
            if decode(&mut out, &enc).is_err() || out != src {
                minlz::cpu::enable_all();
                return code | 3 << 8;
            }
            // The encoder's output must not depend on the tier either.
            let mut enc2 = Vec::new();
            if encode(&mut enc2, src, level).is_err() || enc2 != enc {
                minlz::cpu::enable_all();
                return code | 4 << 8;
            }
            minlz::cpu::enable_all();
        }
        if enc.len() > 4 {
            // Truncated and corrupted blocks fail closed or decode to the stated size.
            for cut in [1, 2, 3, enc.len() / 2, enc.len() - 1] {
                let mut out = Vec::new();
                let _ = decode(&mut out, &enc[..cut]);
            }
            let mut x = 0x1234_5678_9abc_def0u64 ^ code as u64;
            for _ in 0..4 {
                let mut bad = enc.clone();
                let i = (xorshift(&mut x) as usize) % bad.len();
                bad[i] ^= 1 << (xorshift(&mut x) % 8);
                let mut out = Vec::new();
                if decode(&mut out, &bad).is_ok() {
                    let want = decoded_len(&bad).unwrap();
                    if out.len() != want {
                        return code | 5 << 8;
                    }
                }
            }
        }
    }
    0
}

/// Differential self-check over the loaded corpus and synthetic cases. Returns 0 when all pass,
/// else a nonzero code.
#[unsafe(no_mangle)]
pub extern "C" fn mlz_selftest() -> u32 {
    const FAST: [i32; 4] = [4, 5, 6, 261];
    const DEEP: [i32; 2] = [7, 262];
    // Synthetic cases: incompressible, low entropy, long repeats, short and overlapping matches,
    // and the sizes around the SIMD block minimum.
    let mut cases: Vec<Vec<u8>> = Vec::new();
    let mut x = 0xdead_beef_cafe_1234u64;
    let mut rand = vec![0u8; 70_000];
    for b in rand.iter_mut() {
        *b = xorshift(&mut x) as u8;
    }
    cases.push(rand);
    cases.push(vec![0u8; 40_000]);
    cases.push((0..70_000u32).map(|i| (i % 251) as u8).collect());
    cases.push([b"minlz simd blocks ".as_slice(), &vec![b'a'; 50_000]].concat());
    cases.push((0..40u8).cycle().take(33_000).collect());
    cases.push(Vec::new());
    cases.push(vec![7u8]);
    cases.push((0..2048u16).flat_map(|i| i.to_le_bytes()).collect());
    // Overlapping matches: a short period repeated, and a long run at a tiny offset.
    cases.push((0..64u8).cycle().take(50_000).collect());
    cases.push((0..90_000).map(|i| (i * 7 % 13) as u8).collect());
    for (i, c) in cases.iter().enumerate() {
        for levels in [&FAST[..], &DEEP[..]] {
            let code = check_one(c, levels, 0x1000 + i as u32);
            if code != 0 {
                return code;
            }
        }
    }
    with(|s| {
        for i in 0..s.desc.len() / 2 {
            let (off, len) = (s.desc[2 * i] as usize, s.desc[2 * i + 1] as usize);
            let src = s.src[off..off + len].to_vec();
            let levels: &[i32] = if i % 8 == 0 {
                &[4, 5, 6, 7, 261, 262]
            } else {
                &FAST
            };
            let code = check_one(&src, levels, i as u32);
            if code != 0 {
                return code;
            }
        }
        0
    })
}

/// Decodes blocks `first..first+count` of the last [`mlz_encode`] pass, `reps` times, into the
/// reused output buffer, like [`mlz_decode`] for one file. Returns the decoded bytes.
#[unsafe(no_mangle)]
pub extern "C" fn mlz_decode_range(first: usize, count: usize, reps: usize) -> usize {
    with(|s| {
        s.error = 0;
        if 2 * (first + count) > s.index.len() {
            return fail(s, 6);
        }
        let mut total = 0;
        for _ in 0..reps {
            for i in first..first + count {
                let (off, len) = (s.index[2 * i] as usize, s.index[2 * i + 1] as usize);
                let block = &s.store[off..off + len];
                let want = match decoded_len(block) {
                    Ok(n) => n,
                    Err(_) => return fail(s, 2),
                };
                s.out.truncate(want);
                if decode(&mut s.out, block).is_err() || s.out.len() != want {
                    return fail(s, 3);
                }
                total += want;
            }
        }
        total
    })
}

/// Encodes blocks `first..first+count`, `reps` times, into the scratch buffer. It does not touch
/// the stored encodings, so per-file encode timings can be taken next to the whole-corpus pass.
/// Returns the encoded bytes.
#[unsafe(no_mangle)]
pub extern "C" fn mlz_encode_range(level: i32, first: usize, count: usize, reps: usize) -> usize {
    let Some(level) = level_of(level) else {
        return 0;
    };
    with(|s| {
        s.error = 0;
        if 2 * (first + count) > s.index.len() {
            return fail(s, 6);
        }
        let mut total = 0;
        for _ in 0..reps {
            for i in first..first + count {
                let (off, len) = (s.desc[2 * i] as usize, s.desc[2 * i + 1] as usize);
                let src = &s.src[off..off + len];
                s.enc.clear();
                if encode(&mut s.enc, src, level).is_err() {
                    return fail(s, 1);
                }
                total += s.enc.len();
            }
        }
        total
    })
}

/// Turns off the CPU features in `mask` (`minlz::cpu` bits) until [`mlz_enable`].
#[unsafe(no_mangle)]
pub extern "C" fn mlz_disable(mask: u32) {
    if mask == 0 {
        minlz::cpu::enable_all();
    } else {
        minlz::cpu::disable(mask);
    }
}

/// A fixed mixed integer/float loop, to normalize throughput for the machine's current speed.
/// Returns a value that depends on every iteration, so nothing folds away.
#[unsafe(no_mangle)]
pub extern "C" fn mlz_calib(iters: u32) -> u64 {
    let mut x = 0x1234_5678_9abc_def0u64;
    let mut f = 1.000_000_1f64;
    let mut i = 0u32;
    while i < iters {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x = x
            .wrapping_mul(0x2545_f491_4f6c_dd1d)
            .wrapping_add(u64::from(i));
        f = f * 1.000_000_000_1 + (x as f64) * 1e-18;
        i += 1;
    }
    x ^ f.to_bits()
}
