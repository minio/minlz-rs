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

//! Ports of upstream `src/pivco_huffman_primitives_scalar.h` (gather, partitions) and
//! `src/pivco_huffman_hist_scalar.h`.

pub(super) fn gather_generic(ranks: &mut [u8], src: &[u8], s2r: &[u8; 256]) -> u8 {
    let ranks = &mut ranks[..src.len()];
    let mut mx = 0;
    for (r, &s) in ranks.iter_mut().zip(src) {
        let v = s2r[usize::from(s)];
        *r = v;
        mx = mx.max(v);
    }
    mx
}

// The partitions store every rank to both sides and advance one cursor, so they are
// branch-free. The left store lands at nl <= j, i.e. on an already read rank, which makes
// the in-place compaction safe and keeps it inside ranks[:n]; the dead right store lands
// in right[nr:n].

pub(super) fn part_full_generic(
    ranks: &mut [u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    let n = ranks.len();
    let (right, bm) = (&mut right[..n], &mut bm[..n.div_ceil(8)]);
    let (mut nl, mut nr) = (0, 0);
    for (i, b) in bm.iter_mut().enumerate() {
        let mut m = 0u8;
        for k in 0..(n - i * 8).min(8) {
            // SAFETY: nl + nr == j < n, the length of ranks and right.
            unsafe {
                let v = *ranks.get_unchecked(i * 8 + k);
                let g = usize::from(v > thr);
                m |= (g << k) as u8;
                *right.get_unchecked_mut(nr) = v;
                *ranks.get_unchecked_mut(nl) = v;
                nr += g;
                nl += g ^ 1;
            }
        }
        *b = m;
    }
    nr
}

pub(super) fn part_right_generic(ranks: &[u8], right: &mut [u8], bm: &mut [u8], thr: u8) -> usize {
    let n = ranks.len();
    let (right, bm) = (&mut right[..n], &mut bm[..n.div_ceil(8)]);
    let mut nr = 0;
    for (b, g8) in bm.iter_mut().zip(ranks.chunks(8)) {
        let mut m = 0u8;
        for (k, &v) in g8.iter().enumerate() {
            let g = usize::from(v > thr);
            m |= (g << k) as u8;
            // SAFETY: nr <= j < n, the length of right.
            unsafe { *right.get_unchecked_mut(nr) = v };
            nr += g;
        }
        *b = m;
    }
    nr
}

pub(super) fn part_none_generic(ranks: &[u8], bm: &mut [u8], thr: u8) -> usize {
    let bm = &mut bm[..ranks.len().div_ceil(8)];
    let mut nr = 0;
    for (b, g8) in bm.iter_mut().zip(ranks.chunks(8)) {
        let mut m = 0u8;
        for (k, &v) in g8.iter().enumerate() {
            let g = usize::from(v > thr);
            m |= (g << k) as u8;
            nr += g;
        }
        *b = m;
    }
    nr
}

/// Spreads consecutive bytes over 4 sub-histograms so that runs of one symbol do not
/// serialize on a single counter. Byte loads, as in C: taking the bytes out of 64-bit loads
/// costs a shift and a zero-extension each.
pub(super) fn histogram_generic(h: &mut [u32; 256], src: &[u8]) {
    // 4-way u16 counters halve the stack table (2 KB vs 4 KB); each chunk of up to u16::MAX
    // bytes adds at most 16399 to any lane, so u16 cannot overflow.
    for chunk in src.chunks(u16::MAX as usize) {
        let mut c = [[0u16; 256]; 4];
        let (chunks, rest) = chunk.as_chunks::<16>();
        for s in chunks {
            c[0][usize::from(s[0])] += 1;
            c[1][usize::from(s[1])] += 1;
            c[2][usize::from(s[2])] += 1;
            c[3][usize::from(s[3])] += 1;
            c[0][usize::from(s[4])] += 1;
            c[1][usize::from(s[5])] += 1;
            c[2][usize::from(s[6])] += 1;
            c[3][usize::from(s[7])] += 1;
            c[0][usize::from(s[8])] += 1;
            c[1][usize::from(s[9])] += 1;
            c[2][usize::from(s[10])] += 1;
            c[3][usize::from(s[11])] += 1;
            c[0][usize::from(s[12])] += 1;
            c[1][usize::from(s[13])] += 1;
            c[2][usize::from(s[14])] += 1;
            c[3][usize::from(s[15])] += 1;
        }
        for &b in rest {
            c[0][usize::from(b)] += 1;
        }
        for (i, x) in h.iter_mut().enumerate() {
            let sum =
                u32::from(c[0][i]) + u32::from(c[1][i]) + u32::from(c[2][i]) + u32::from(c[3][i]);
            *x = x.wrapping_add(sum);
        }
    }
}
