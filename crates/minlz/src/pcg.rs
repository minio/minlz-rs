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

//! Go's `math/rand/v2` PCG source, whose algorithm Go fixes, so the dictionary builder picks the
//! samples that Go's does.
//!
//! pivco's test support includes this file with `#[path]` and adds the methods its tests use, so
//! it uses nothing of the crate.

/// Go's `rand.PCG`.
pub struct Pcg {
    hi: u64,
    lo: u64,
}

impl Pcg {
    /// Go's `rand.NewPCG(seed1, seed2)`.
    pub fn new(seed1: u64, seed2: u64) -> Self {
        Pcg {
            hi: seed1,
            lo: seed2,
        }
    }

    fn step(&mut self) -> (u64, u64) {
        const MUL_HI: u64 = 2549297995355413924;
        const MUL_LO: u64 = 4865540595714422341;
        const INC_HI: u64 = 6364136223846793005;
        const INC_LO: u64 = 1442695040888963407;
        let m = u128::from(self.lo) * u128::from(MUL_LO);
        let hi = ((m >> 64) as u64)
            .wrapping_add(self.hi.wrapping_mul(MUL_LO))
            .wrapping_add(self.lo.wrapping_mul(MUL_HI));
        let (lo, c) = (m as u64).overflowing_add(INC_LO);
        let hi = hi.wrapping_add(INC_HI).wrapping_add(u64::from(c));
        (self.hi, self.lo) = (hi, lo);
        (hi, lo)
    }

    /// Go's `(*PCG).Uint64`.
    pub fn uint64(&mut self) -> u64 {
        const CHEAP_MUL: u64 = 0xda942042e4dd58b5;
        let (mut hi, lo) = self.step();
        hi ^= hi >> 32;
        hi = hi.wrapping_mul(CHEAP_MUL);
        hi ^= hi >> 48;
        hi.wrapping_mul(lo | 1)
    }
}
