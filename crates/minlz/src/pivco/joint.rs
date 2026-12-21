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

//! Code length shaping: a port of upstream `pivco_joint_optimize_lengths`
//! (`src/joint_lengths.c`) with `PIVCO_EFFORT_FASTER_DECOMPRESS` and the scalar DP sweep
//! (`PIVCO_JOINT_SCALAR`), under upstream's fixed model: lambda 0.1, gamma 170, kappa 0, mu_cst 1
//! and no FSE term. kappa 0 makes `dp_take_order`'s take order b descending, and lambda 0.1
//! always meets its exactness condition, so it is folded away.
//!
//! MinLZ deviations: blocks is 1, since a table codes one block of at most
//! [`MAX_BLOCK_SIZE`](super::MAX_BLOCK_SIZE) symbols (upstream counts `PIVCO_BLOCK_SIZE` blocks);
//! ghost symbols come from [lo,hi) only.
//!
//! Float rounding is upstream's with `-ffp-contract=off`; Rust never fuses a multiply and an add.
//! The constants are those of Go's port, which folds untyped constant expressions exactly:
//! 2·lambda·gamma is 34, lambda·gamma 17 and 1+lambda 1.1.

use super::MAX_CODE_LEN;
use super::huffman::{Leaf, sort_leaves};

/// Bits one merge pass is worth.
const LAMBDA: f64 = 0.1;
/// Cost of one schedule record, in merged symbols.
const GAMMA: u64 = 170;
// Upstream's auto tier groups larger alphabets by 2 or 4, so it never solves more.
const MAX: usize = 64;
const W: usize = MAX / 2 + 1;
const PLANE: usize = (MAX + 1) * W;

/// The scratch of [`Shaper::shape`]. Its large tables are on the heap, so building one needs
/// little stack; keep it with other long-lived encoder state.
pub struct Shaper {
    pub(super) leaves: [Leaf; 256],
    /// Prefix sums of `leaves[].freq`.
    pub(super) p: [f64; 257],
    /// `[t&1][b][j]`: P[k+2^b]-P[k], k = 2j+(t&1).
    pub(super) dpt: [[[f32; W]; 9]; 2],
    /// P[k]-P[k-1].
    pub(super) dp0: [f32; MAX + 1],
    /// `[t][j]`: k = 2j+(t&1) groups placed, t-k open slots.
    pub(super) cost: Box<[f32; PLANE]>,
    /// Per level and cell: the set of flat depths taken.
    pub(super) arch: Box<[[u16; PLANE]; MAX_CODE_LEN]>,
}

impl Default for Shaper {
    fn default() -> Self {
        Shaper {
            leaves: [Leaf::default(); 256],
            p: [0.0; 257],
            dpt: [[[0.0; W]; 9]; 2],
            dp0: [0.0; MAX + 1],
            cost: vec![0.0; PLANE].into_boxed_slice().try_into().unwrap(),
            arch: vec![[0; PLANE]; MAX_CODE_LEN]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
        }
    }
}

impl Shaper {
    /// Reshapes lens, the code lengths [`build_lengths`](super::build_lengths) set for h, so that
    /// a [`Table`](super::Table) built from them decodes faster, for at most 1.5% more coded
    /// bits. It reports whether lens changed. Up to 3 unused symbols may get codes, the first
    /// unused ones in [lo,hi), lo <= hi <= 256. Without enough of them lens is kept.
    pub fn shape(&mut self, h: &[u64; 256], lens: &mut [u8; 256], lo: usize, hi: usize) -> bool {
        let mut n = 0;
        let mut or = 0;
        for (i, &f) in h.iter().enumerate() {
            if f != 0 {
                let f = f.min(u32::MAX.into());
                self.leaves[n] = Leaf {
                    freq: f,
                    sym: i as u8,
                };
                n += 1;
                or |= f;
            }
        }
        if n < 2 {
            return false;
        }
        let l = &mut self.leaves[..n];
        sort_leaves(l, or);
        l.reverse();
        let p = &mut self.p;
        p[0] = 0.0;
        for (i, x) in l.iter().enumerate() {
            p[i + 1] = p[i] + x.freq as f64;
        }

        // 2^glog freq-sorted symbols at length L are a depth-glog flat, so the grouped problem
        // is the same one glog levels shallower. Ghosts pad the alphabet to whole groups.
        let glog = if n > 128 {
            2
        } else if n > 64 {
            1
        } else {
            0
        };
        let mut c = lo;
        while n & ((1 << glog) - 1) != 0 {
            if c >= hi {
                return false;
            }
            if h[c] == 0 {
                self.leaves[n] = Leaf {
                    freq: 0,
                    sym: c as u8,
                };
                p[n + 1] = p[n];
                n += 1;
            }
            c += 1;
        }
        // Symbols per length; bit b set is a chunk of 2^b.
        let mut bl = [0u16; MAX_CODE_LEN + 1];
        if !self.solve(n >> glog, glog, &mut bl) {
            return false;
        }

        // The most frequent symbols get the cheapest chunks. A chunk costs L+lambda*(L-b) per
        // symbol, which orders them by length for any b <= 8. Ghosts sort last.
        let mut cand = [0u8; 256];
        let mut k = 0;
        for (ln, &c) in bl.iter().enumerate().skip(1) {
            let c = usize::from(c);
            for x in &self.leaves[k..k + c] {
                cand[usize::from(x.sym)] = ln as u8;
            }
            k += c;
        }
        let mut cnt = [0u16; MAX_CODE_LEN + 1];
        for &x in lens.iter() {
            cnt[usize::from(x)] += 1;
        }
        let (bits_b, time_b) = shape_cost(h, lens, &cnt);
        let (bits_c, time_c) = shape_cost(h, &cand, &bl);
        if time_c as f64 > 0.90 * time_b as f64 || bits_c as f64 > 1.015 * bits_b as f64 {
            return false;
        }
        *lens = cand;
        true
    }

    /// Upstream `solve_slot_dp` on sigma <= 64 groups of 2^glog symbols, with prefix sums
    /// `p[k << glog]`. On success it sets bl to the chosen chunks per real length.
    ///
    /// A state is k groups placed with s open slots at the current level; takes of 2^b groups
    /// keep t = k+s, so rows are diagonals t, and only k = t (mod 2) is stored (j = k>>1):
    /// lone-leaf takes, the only parity flip, are folded into the doubling to the next level.
    fn solve(&mut self, sigma: usize, glog: usize, bl: &mut [u16; MAX_CODE_LEN + 1]) -> bool {
        let (lmax, bcap) = (MAX_CODE_LEN - glog, 8 - glog);
        // lambda*gamma per record: a flat take adds its own and the merge above it, a lone leaf
        // one, but a grouped lone leaf is a flat.
        const TC1: f32 = 34.0;
        let tc0: f32 = if glog > 0 { TC1 } else { 17.0 };
        let Shaper {
            p,
            dpt,
            dp0,
            cost,
            arch,
            ..
        } = self;
        for (par, dp) in dpt.iter_mut().enumerate() {
            for (b, dp) in dp.iter_mut().enumerate().take(bcap + 1).skip(1) {
                for k in (par..).step_by(2).take_while(|k| k + (1 << b) <= sigma) {
                    dp[k >> 1] = (p[(k + (1 << b)) << glog] - p[k << glog]) as f32;
                }
            }
        }
        for k in 1..=sigma {
            dp0[k] = (p[k << glog] - p[(k - 1) << glog]) as f32;
        }
        // Diagonals at level L: at most 2^L slots, and enough to place the rest below.
        let (mut tlo, mut thi) = ([0; MAX_CODE_LEN + 1], [0; MAX_CODE_LEN + 1]);
        for ln in 1..=lmax {
            let h = lmax - ln;
            thi[ln] = (1 << ln).min(sigma);
            tlo[ln] = ((sigma + (1 << h) - 1) >> h).max(1);
        }

        let w = (sigma >> 1) + 1;
        let cost = &mut cost[..(sigma + 1) * w];
        cost[tlo[1] * w..(thi[1] + 1) * w].fill(f32::INFINITY);
        cost[2 * w] = 0.0; // level 1 entry: k = 0, s = 2
        // Every cell read below was written in this call: rows and cells are cut to the
        // capacity band, which takes and the doubling preserve.
        for ln in 1..=lmax {
            let h = lmax - ln;
            let arch = &mut arch[ln - 1][..cost.len()];
            for t in tlo[ln]..=thi[ln] {
                let Some(jcap) = row_cap(t, h, sigma) else {
                    continue;
                };
                let row = &mut cost[t * w..][..jcap + 1];
                let prow = &mut arch[t * w..][..jcap + 1];
                prow.fill(0);
                for b in (1..=ln.min(bcap)).rev() {
                    let step = 1 << (b - 1);
                    if jcap < step {
                        continue;
                    }
                    let m = jcap + 1 - step;
                    let a = (ln as f64 + LAMBDA * (ln - b) as f64) as f32;
                    let d = &dpt[t & 1][b][..m];
                    let bit = 1u16 << b;
                    // Descending, so a dest is never a source of the same take. Upstream skips
                    // infinite sources, which can never win anyway.
                    for j in (0..m).rev() {
                        let c = row[j] + a * d[j] + TC1;
                        if c < row[j + step] {
                            row[j + step] = c;
                            prow[j + step] = prow[j] | bit;
                        }
                    }
                }
            }
            if ln == lmax {
                break;
            }
            // Doubling s' = 2s, in place with rows and cells descending: dest (t', k) reads
            // (t, k), t = (t'+k)/2, on rows <= t', or (t, k-1) plus a lone leaf if k and t
            // differ in parity. The one same-row read is the top cell reading itself first.
            let a0 = (ln as f64 * 1.1) as f32;
            for tp in (tlo[ln + 1]..=thi[ln + 1]).rev() {
                let Some(jcap) = row_cap(tp, h - 1, sigma) else {
                    continue;
                };
                let (pp, nrow) = (tp & 1, tp * w);
                let t0 = (tp + pp) >> 1;
                // t0 >= tlo[ln], so only the top of the source band cuts.
                let jhi = (thi[ln] - t0).min(jcap);
                cost[nrow + jhi + 1..=nrow + jcap].fill(f32::INFINITY);
                for j in (jhi.saturating_sub(1)..=jhi).rev() {
                    let d = ((t0 + j) ^ pp) & 1;
                    // k = 0 has no lone-leaf source.
                    let floor = if d == 1 && pp == 0 && j & 1 == 0 {
                        2
                    } else {
                        0
                    };
                    for jj in (floor..=j).rev().step_by(2) {
                        let (t, k) = (t0 + jj, 2 * jj + pp);
                        let src = cost[t * w + ((k - d - (t & 1)) >> 1)];
                        cost[nrow + jj] = if d == 0 { src } else { src + a0 * dp0[k] + tc0 };
                    }
                    if floor == 2 {
                        cost[nrow] = f32::INFINITY;
                    }
                }
            }
        }
        // Costs are sums of non-negative terms, so this is upstream's !(cost < inf).
        if !cost[sigma * w + (sigma >> 1)].is_finite() {
            return false;
        }
        // Backtrack: an odd s at the end of a level means it took a lone leaf.
        let (mut k, mut sl) = (sigma, 0);
        for ln in (1..=lmax).rev() {
            let t = k + sl;
            let odd = sl & 1;
            let picks = arch[ln - 1][t * w + ((k - odd - (t & 1)) >> 1)] | odd as u16;
            bl[ln + glog] = picks << glog;
            k -= usize::from(picks);
            sl += usize::from(picks);
            if ln > 1 {
                sl >>= 1;
            }
        }
        true
    }
}

/// Returns the coded bits and the decode time upstream's guard prices
/// (`realized_chunk_weights`, `chunk_list_time`) for lens, whose per-length counts are cnt.
/// [`Table`](super::Table) splits each length's symbols, ascending, into chunks of the set bits
/// of its count, largest first: symbol i of length L is in the chunk of 2^b, b one less than
/// the bit length of cnt^i, rooted at depth L-b. A merge costs the symbols passing through it,
/// so each symbol pays once per ancestor of its chunk, and each merge and each chunk but a lone
/// leaf is a record. The C sums doubles of integers below 2^53, which is exact, so integer sums
/// are equal.
pub(super) fn shape_cost(
    h: &[u64; 256],
    lens: &[u8; 256],
    cnt: &[u16; MAX_CODE_LEN + 1],
) -> (u64, u64) {
    let mut pos = [0u16; MAX_CODE_LEN + 1];
    let (mut nbits, mut time) = (0, 0);
    for (&f, &l) in h.iter().zip(lens) {
        if l == 0 {
            continue;
        }
        let l = usize::from(l);
        let f = f.min(u32::MAX.into());
        let b = (u16::BITS - (cnt[l] ^ pos[l]).leading_zeros()) as usize;
        nbits += f * l as u64;
        time += f * (l + 1 - b) as u64;
        pos[l] += 1;
    }
    // Merges: one less than chunks.
    let mut recs = -1i64;
    for &c in &cnt[1..] {
        recs += 2 * i64::from(c.count_ones()) - i64::from(c & 1);
    }
    (nbits, time + GAMMA * recs as u64)
}

/// Returns the largest j on diagonal t whose k = 2j+(t&1) groups placed leave t-k slots, h
/// levels above the bottom, for the other sigma-k; None if there is none.
fn row_cap(t: usize, h: usize, sigma: usize) -> Option<usize> {
    let mut kcap = t;
    if h > 0 {
        kcap = ((t << h).checked_sub(sigma)? / ((1 << h) - 1)).min(t);
    }
    // None for kcap 0 on odd t.
    Some(kcap.checked_sub(t & 1)? >> 1)
}
