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

//! XXH3 64-bit, seed 0, with the default secret: the hash of dictionary IDs (SPEC_DICT.md 1.1).
//! Written from the XXH3 specification (xxHash `doc/xxhash_spec.md`) as plain scalar code, so the
//! reference shares no hash code with the main implementation.

/// The default secret.
const SECRET: [u8; 192] = [
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
    0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
    0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
    0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
    0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
    0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
    0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
    0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
    0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
];

const PRIME32_1: u64 = 0x9e37_79b1;
const PRIME32_2: u64 = 0x85eb_ca77;
const PRIME32_3: u64 = 0xc2b2_ae3d;
const PRIME64_1: u64 = 0x9e37_79b1_85eb_ca87;
const PRIME64_2: u64 = 0xc2b2_ae3d_27d4_eb4f;
const PRIME64_3: u64 = 0x1656_67b1_9e37_79f9;
const PRIME64_4: u64 = 0x85eb_ca77_c2b2_ae63;
const PRIME64_5: u64 = 0x27d4_eb2f_1656_67c5;
const PRIME_MX1: u64 = 0x1656_6791_9e37_79f9;
const PRIME_MX2: u64 = 0x9fb2_1c65_1e98_df25;

const STRIPE_LEN: usize = 64;
/// Stripes per block: the secret advances 8 bytes per stripe, and a stripe reads 64 bytes of it.
const STRIPES_PER_BLOCK: usize = (SECRET.len() - STRIPE_LEN) / 8;

fn read64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().expect("8 bytes"))
}

fn read32(b: &[u8], i: usize) -> u64 {
    u32::from_le_bytes(b[i..i + 4].try_into().expect("4 bytes")).into()
}

/// The 128-bit product of `a` and `b`, its halves xored.
fn mul_fold(a: u64, b: u64) -> u64 {
    let p = u128::from(a) * u128::from(b);
    p as u64 ^ (p >> 64) as u64
}

fn xxh64_avalanche(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(PRIME64_2);
    h ^= h >> 29;
    h = h.wrapping_mul(PRIME64_3);
    h ^ (h >> 32)
}

fn avalanche(mut h: u64) -> u64 {
    h ^= h >> 37;
    h = h.wrapping_mul(PRIME_MX1);
    h ^ (h >> 32)
}

/// Mixes the 16 bytes of `b` at `i` with the 16 bytes of the secret at `s`.
fn mix16(b: &[u8], i: usize, s: usize) -> u64 {
    mul_fold(
        read64(b, i) ^ read64(&SECRET, s),
        read64(b, i + 8) ^ read64(&SECRET, s + 8),
    )
}

/// Returns the XXH3 64-bit hash of `b`.
pub(super) fn xxh3_64(b: &[u8]) -> u64 {
    let n = b.len();
    let len = n as u64;
    match n {
        0 => xxh64_avalanche(read64(&SECRET, 56) ^ read64(&SECRET, 64)),
        1..=3 => {
            let c =
                u64::from(b[0]) << 16 | u64::from(b[n >> 1]) << 24 | u64::from(b[n - 1]) | len << 8;
            xxh64_avalanche(c ^ (read32(&SECRET, 0) ^ read32(&SECRET, 4)))
        }
        4..=8 => {
            let v = read32(b, n - 4) + (read32(b, 0) << 32);
            let mut h = v ^ (read64(&SECRET, 8) ^ read64(&SECRET, 16));
            h ^= h.rotate_left(49) ^ h.rotate_left(24);
            h = h.wrapping_mul(PRIME_MX2);
            h ^= (h >> 35).wrapping_add(len);
            h = h.wrapping_mul(PRIME_MX2);
            h ^ (h >> 28)
        }
        9..=16 => {
            let lo = read64(b, 0) ^ (read64(&SECRET, 24) ^ read64(&SECRET, 32));
            let hi = read64(b, n - 8) ^ (read64(&SECRET, 40) ^ read64(&SECRET, 48));
            avalanche(
                len.wrapping_add(lo.swap_bytes())
                    .wrapping_add(hi)
                    .wrapping_add(mul_fold(lo, hi)),
            )
        }
        17..=128 => {
            // Pairs of 16 bytes from both ends, one pair per 32 bytes.
            let mut acc = len.wrapping_mul(PRIME64_1);
            for i in 0..=(n - 1) / 32 {
                acc = acc
                    .wrapping_add(mix16(b, 16 * i, 32 * i))
                    .wrapping_add(mix16(b, n - 16 * (i + 1), 32 * i + 16));
            }
            avalanche(acc)
        }
        129..=240 => {
            let mut acc = len.wrapping_mul(PRIME64_1);
            for i in 0..8 {
                acc = acc.wrapping_add(mix16(b, 16 * i, 16 * i));
            }
            acc = avalanche(acc);
            for i in 8..n / 16 {
                acc = acc.wrapping_add(mix16(b, 16 * i, 16 * (i - 8) + 3));
            }
            avalanche(acc.wrapping_add(mix16(b, n - 16, 136 - 17)))
        }
        _ => long(b),
    }
}

/// Adds the stripe of 64 bytes of `b` at `i`, with the secret at `s`, to the accumulators.
fn stripe(acc: &mut [u64; 8], b: &[u8], i: usize, s: usize) {
    for (j, k) in (0..8).map(|j| (j, read64(b, i + 8 * j))) {
        let key = k ^ read64(&SECRET, s + 8 * j);
        acc[j ^ 1] = acc[j ^ 1].wrapping_add(k);
        acc[j] = acc[j].wrapping_add((key & 0xffff_ffff) * (key >> 32));
    }
}

/// The hash of inputs above 240 bytes: blocks of 16 stripes, each block followed by a scramble.
fn long(b: &[u8]) -> u64 {
    let n = b.len();
    let mut acc = [
        PRIME32_3, PRIME64_1, PRIME64_2, PRIME64_3, PRIME64_4, PRIME32_2, PRIME64_5, PRIME32_1,
    ];
    let block = STRIPE_LEN * STRIPES_PER_BLOCK;
    let blocks = (n - 1) / block;
    for k in 0..blocks {
        for s in 0..STRIPES_PER_BLOCK {
            stripe(&mut acc, b, k * block + s * STRIPE_LEN, 8 * s);
        }
        for (j, a) in acc.iter_mut().enumerate() {
            let x = (*a ^ (*a >> 47)) ^ read64(&SECRET, SECRET.len() - STRIPE_LEN + 8 * j);
            *a = x.wrapping_mul(PRIME32_1);
        }
    }
    // The stripes of the last block, then the last 64 bytes, which may overlap them.
    for s in 0..(n - 1 - blocks * block) / STRIPE_LEN {
        stripe(&mut acc, b, blocks * block + s * STRIPE_LEN, 8 * s);
    }
    stripe(&mut acc, b, n - STRIPE_LEN, SECRET.len() - STRIPE_LEN - 7);
    let mut h = (n as u64).wrapping_mul(PRIME64_1);
    for i in 0..4 {
        h = h.wrapping_add(mul_fold(
            acc[2 * i] ^ read64(&SECRET, 11 + 16 * i),
            acc[2 * i + 1] ^ read64(&SECRET, 11 + 16 * i + 8),
        ));
    }
    avalanche(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compares with the main implementation, over every length up to 3 blocks and some longer.
    #[test]
    #[cfg_attr(miri, ignore = "thousands of hashes, which run no unsafe code")]
    fn reference_xxh3() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let b: Vec<u8> = (0..70_000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let lens = (0..3200).chain([4096, 4097, 65535, 65536, 70_000]);
        for n in lens {
            assert_eq!(xxh3_64(&b[..n]), crate::xxh3::hash(&b[..n]), "length {n}");
        }
        // xxHash's sanity check: the empty input.
        assert_eq!(xxh3_64(&[]), 0x2d06_8005_38d3_94c2);
    }
}
