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

//! SIMD128 stripe loop for builds with WebAssembly SIMD enabled. `i32x4_shuffle` splits adjacent
//! 64-bit lane pairs into low and high 32-bit halves for `u64x2_extmul_{low,high}_u32x4`, and
//! `i64x2_shuffle::<1, 0>` swaps adjacent lanes for `acc[i ^ 1] += data[i]`.

use core::arch::wasm32::*;

use super::{KEY, Kernel, PRIME32_1, STRIPE, key};

/// Loads 16 little-endian bytes into a `v128`; LLVM lowers this to an unaligned `v128.load`.
#[inline(always)]
fn load16(b: &[u8; 16]) -> v128 {
    let x = u128::from_le_bytes(*b);
    u64x2(x as u64, (x >> 64) as u64)
}

pub(super) struct Wasm;

impl Kernel for Wasm {
    type Acc = [v128; 4];
    // Four independent vectors already provide four add chains. Splitting would
    // need sixteen live vectors before accounting for keys and products.
    const SPLIT: bool = false;

    #[inline(always)]
    unsafe fn load(a: &[u64; 8]) -> Self::Acc {
        core::array::from_fn(|i| u64x2(a[2 * i], a[2 * i + 1]))
    }

    #[inline(always)]
    unsafe fn store(acc: Self::Acc, a: &mut [u64; 8]) {
        for (i, v) in acc.into_iter().enumerate() {
            a[2 * i] = u64x2_extract_lane::<0>(v);
            a[2 * i + 1] = u64x2_extract_lane::<1>(v);
        }
    }

    #[inline(always)]
    unsafe fn zero() -> Self::Acc {
        [u64x2_splat(0); 4]
    }

    #[inline(always)]
    unsafe fn add(a: Self::Acc, b: Self::Acc) -> Self::Acc {
        core::array::from_fn(|i| u64x2_add(a[i], b[i]))
    }

    #[inline(always)]
    unsafe fn stripe(acc: &mut Self::Acc, p: &[u8; STRIPE], k: &[u8; STRIPE]) {
        let p = p.as_chunks::<16>().0;
        let k = k.as_chunks::<16>().0;
        for i in [0, 2] {
            let (a, b) = (load16(&p[i]), load16(&p[i + 1]));
            let (ka, kb) = (load16(&k[i]), load16(&k[i + 1]));
            // Transpose once for four products, using both halves of each shuffle.
            let x = v128_xor(a, ka);
            let y = v128_xor(b, kb);
            let lo = i32x4_shuffle::<0, 2, 4, 6>(x, y);
            let hi = i32x4_shuffle::<1, 3, 5, 7>(x, y);
            let pa = u64x2_extmul_low_u32x4(lo, hi);
            let pb = u64x2_extmul_high_u32x4(lo, hi);
            acc[i] = u64x2_add(acc[i], u64x2_add(pa, i64x2_shuffle::<1, 0>(a, a)));
            acc[i + 1] = u64x2_add(acc[i + 1], u64x2_add(pb, i64x2_shuffle::<1, 0>(b, b)));
        }
    }

    #[inline(always)]
    unsafe fn scramble(acc: &mut Self::Acc) {
        let k = key(KEY.len() - STRIPE).as_chunks::<16>().0;
        for (a, secret) in acc.iter_mut().zip(k) {
            let x = v128_xor(v128_xor(*a, u64x2_shr(*a, 47)), load16(secret));
            *a = u64x2_mul(x, u64x2_splat(PRIME32_1));
        }
    }
}
