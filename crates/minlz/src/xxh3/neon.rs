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

//! NEON stripe loop (baseline on aarch64), as zeebo/xxh3#37 has it, after upstream xxHash's
//! `XXH3_NEON_LANES=6`: lanes 0-5 run in vectors and lanes 6 and 7 on the integer pipes beside
//! them, as the vector pipes bound the loop. `vuzp1q`/`vuzp2q` split two vectors into their 32-bit
//! halves for one `vmlal`/`vmlal_high` pair. The data adds of `acc[i ^ 1] += data[i]` go
//! unswapped into sums that are swapped once, before the scramble and on store, instead of once
//! per stripe. Little-endian only: the byte loads are reinterpreted as 64-bit lanes.

use core::arch::aarch64::*;
use core::arch::asm;

use super::{BLOCK, KEY, Kernel, PRIME32_1, STRIPE, key, r64};

/// [`super::accum`] on NEON.
///
/// # Safety
///
/// The CPU has NEON.
#[target_feature(enable = "neon")]
pub(super) unsafe fn accum_neon(a: &mut [u64; 8], p: &[u8]) {
    // SAFETY: the caller checked NEON.
    unsafe { super::accum::<Neon>(a, p) }
}

/// [`super::blocks`] on NEON.
///
/// # Safety
///
/// The CPU has NEON.
#[target_feature(enable = "neon")]
pub(super) unsafe fn blocks_neon(a: &mut [u64; 8], p: &[u8], n: usize) {
    // SAFETY: the caller checked NEON.
    unsafe { super::blocks::<Neon>(a, p, n) }
}

/// Loads 16 bytes at p as two little-endian 64-bit lanes.
///
/// # Safety
///
/// p is readable for 16 bytes and the CPU has NEON.
#[inline(always)]
unsafe fn vld(p: *const u8) -> uint64x2_t {
    // SAFETY: forwarded caller contract.
    unsafe { vreinterpretq_u64_u8(vld1q_u8(p)) }
}

/// Returns the address of KEY from an asm that runs where it is called: LLVM would otherwise
/// fold the key of an unrolled block into constants, or hoist its loads out of the loop over
/// blocks, and spill either.
#[inline(always)]
#[allow(
    clippy::pointers_in_nomem_asm_block,
    reason = "the asm only passes the pointer through a register"
)]
fn key_ptr() -> *const u8 {
    let mut p = KEY.as_ptr();
    // SAFETY: the template is empty; it neither reads nor writes memory.
    unsafe { asm!("/* {0} */", inout(reg) p, options(nomem, nostack, preserves_flags)) };
    p
}

struct Neon;

/// The accumulators: lanes 0-5 without the swapped data terms, which d holds unswapped, and
/// lanes 6 and 7.
#[derive(Clone, Copy)]
struct Acc {
    v: [uint64x2_t; 3],
    d: [uint64x2_t; 3],
    s: [u64; 2],
}

/// Returns lanes 0-5 with the data terms of d swapped into them.
///
/// # Safety
///
/// The CPU has NEON.
#[inline(always)]
unsafe fn fold(a: &Acc) -> [uint64x2_t; 3] {
    // SAFETY: the caller checked NEON.
    core::array::from_fn(|i| unsafe { vaddq_u64(a.v[i], vextq_u64::<1>(a.d[i], a.d[i])) })
}

#[inline(always)]
fn mul32(x: u64) -> u64 {
    (x & 0xFFFF_FFFF) * (x >> 32)
}

impl Kernel for Neon {
    type Acc = Acc;
    // Lanes 0-5 already chain one multiply-add and one add per stripe; four sums would take
    // 24 vector registers.
    const SPLIT: bool = false;

    #[inline(always)]
    unsafe fn load(a: &[u64; 8]) -> Acc {
        // SAFETY: the caller checked NEON; the loads read 16 bytes inside a.
        unsafe {
            Acc {
                v: core::array::from_fn(|i| vld1q_u64(a.as_ptr().add(2 * i))),
                d: [vdupq_n_u64(0); 3],
                s: [a[6], a[7]],
            }
        }
    }

    #[inline(always)]
    unsafe fn store(acc: Acc, a: &mut [u64; 8]) {
        // SAFETY: the caller checked NEON; the stores write 16 bytes inside a.
        unsafe {
            for (i, v) in fold(&acc).into_iter().enumerate() {
                vst1q_u64(a.as_mut_ptr().add(2 * i), v);
            }
        }
        a[6..].copy_from_slice(&acc.s);
    }

    #[inline(always)]
    unsafe fn zero() -> Acc {
        // SAFETY: the caller checked NEON.
        let z = unsafe { vdupq_n_u64(0) };
        Acc {
            v: [z; 3],
            d: [z; 3],
            s: [0; 2],
        }
    }

    #[inline(always)]
    unsafe fn add(a: Acc, b: Acc) -> Acc {
        // SAFETY: the caller checked NEON.
        unsafe {
            Acc {
                v: core::array::from_fn(|i| vaddq_u64(a.v[i], b.v[i])),
                d: core::array::from_fn(|i| vaddq_u64(a.d[i], b.d[i])),
                s: [a.s[0].wrapping_add(b.s[0]), a.s[1].wrapping_add(b.s[1])],
            }
        }
    }

    #[inline(always)]
    unsafe fn stripe(acc: &mut Acc, p: &[u8; STRIPE], k: &[u8; STRIPE]) {
        // SAFETY: the caller checked NEON; the loads read 16 bytes inside p and k.
        unsafe {
            let d: [uint64x2_t; 3] = core::array::from_fn(|i| vld(p.as_ptr().add(16 * i)));
            let x: [uint32x4_t; 3] = core::array::from_fn(|i| {
                vreinterpretq_u32_u64(veorq_u64(d[i], vld(k.as_ptr().add(16 * i))))
            });
            let (lo, hi) = (vuzp1q_u32(x[0], x[1]), vuzp2q_u32(x[0], x[1]));
            acc.v[0] = vmlal_u32(acc.v[0], vget_low_u32(lo), vget_low_u32(hi));
            acc.v[1] = vmlal_high_u32(acc.v[1], lo, hi);
            let x2 = vreinterpretq_u64_u32(x[2]);
            acc.v[2] = vmlal_u32(acc.v[2], vmovn_u64(x2), vshrn_n_u64::<32>(x2));
            for (s, d) in acc.d.iter_mut().zip(d) {
                *s = vaddq_u64(*s, d);
            }
        }
        let (d6, d7) = (r64(p, 48), r64(p, 56));
        let (x6, x7) = (d6 ^ r64(k, 48), d7 ^ r64(k, 56));
        acc.s[0] = acc.s[0].wrapping_add(d7).wrapping_add(mul32(x6));
        acc.s[1] = acc.s[1].wrapping_add(d6).wrapping_add(mul32(x7));
    }

    /// The stripes unrolled, with their key read from KEY: stripe s reads it from byte 8s on,
    /// so stripe s+2 reads 32 of its bytes one vector further down, and LLVM loads one vector
    /// and one word of key per stripe. zeebo/xxh3#37 rotates registers for this: loading 64
    /// bytes of key for every stripe cost it about 15%.
    #[inline(always)]
    unsafe fn block(acc: &mut Acc, b: &[u8; BLOCK]) {
        let (k, st) = (key_ptr(), b.as_chunks::<STRIPE>().0);
        macro_rules! stripes {
            ($($s:literal)*) => {$(
                // SAFETY: the caller checked NEON; KEY has 64 bytes from 8 * 15 on.
                unsafe { Self::stripe(acc, &st[$s], &*k.add(8 * $s).cast()) };
            )*};
        }
        stripes!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
    }

    #[inline(always)]
    unsafe fn scramble(acc: &mut Acc) {
        let k = key(KEY.len() - STRIPE);
        // SAFETY: the caller checked NEON; the loads read 16 bytes inside k.
        unsafe {
            let prime = vdup_n_u32(PRIME32_1 as u32);
            let z = vdupq_n_u64(0);
            for (i, a) in fold(acc).into_iter().enumerate() {
                let x = veorq_u64(
                    veorq_u64(a, vshrq_n_u64::<47>(a)),
                    vld(k.as_ptr().add(16 * i)),
                );
                let lo = vmull_u32(vmovn_u64(x), prime);
                let hi = vmull_u32(vshrn_n_u64::<32>(x), prime);
                acc.v[i] = vaddq_u64(lo, vshlq_n_u64::<32>(hi));
                acc.d[i] = z;
            }
        }
        for (i, a) in acc.s.iter_mut().enumerate() {
            *a = (*a ^ *a >> 47 ^ r64(k, 48 + 8 * i)).wrapping_mul(PRIME32_1);
        }
    }
}
