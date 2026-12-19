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

//! Compact, caller-owned, 2-generation cache of compiled `pivco` decode tables.
//!
//! Full [`Table`] values take ~1.6 KiB each, whereas typical SIMD-block tables use ~20 schedule
//! records, ~115 `r2s` bytes, and <= 12 serialized header bytes (~205 B total). Packing entries
//! into two flat arenas (`cur` and `prev`) cuts memory ~6–8× while keeping every `&[u8; R2S_LEN]`
//! slice valid and safe for all SIMD tiers via a shared trailing `R2S_LEN`-byte pad at the end of
//! each arena's byte buffer.
//!
//! A 4-way set-associative generational directory gives O(1) rotation with no directory scan:
//! - Hits in `cur` are served in place with zero copying.
//! - Hits in `prev` promote into `cur` (when space permits) so hot tables survive rotation.
//! - Between blocks—when no stream borrows from either arena—a full `cur` resets `prev`, swaps
//!   the two arenas, and bumps `cur_gen`. Any older generation tag in the directory is stale.

use crate::pivco::{R2S_LEN, Rec, Table};

const WAYS: usize = 4;
pub(crate) const MIN_CACHE_BYTES: usize = 8192;

/// 12-byte packed entry descriptor (`r2s` starts immediately after `raw`).
#[derive(Clone, Copy)]
struct EntryMeta {
    /// `(stream << 3) | mode`.
    tag: u8,
    raw_len: u8,
    /// Active schedule length (`1..=255`).
    nsched: u8,
    /// `nranks - 1` (`nranks` is `2..=256`).
    nranks_m1: u8,
    raw_off: u32,
    sched_off: u32,
}

#[derive(Default)]
struct Arena {
    meta: Vec<EntryMeta>,
    /// Packed `raw` headers and `r2s` slices, always maintaining `bytes.len() >= bytes_used + R2S_LEN`.
    bytes: Vec<u8>,
    bytes_used: usize,
    /// Packed `Rec` schedule records (3 bytes each).
    sched: Vec<Rec>,
}

/// Reserves room for `need` additional elements without doubling far past `rem_bytes`.
fn reserve_capped<T>(v: &mut Vec<T>, need: usize, min_bytes: usize, rem_bytes: usize) {
    if v.capacity() - v.len() >= need {
        return;
    }
    let elem = core::mem::size_of::<T>();
    let max_extra = (rem_bytes / elem).max(need);
    let extra = v.capacity().max(min_bytes / elem).clamp(need, max_extra);
    v.reserve_exact(extra);
}

impl Arena {
    fn reset(&mut self) {
        self.meta.clear();
        self.bytes.clear();
        self.bytes_used = 0;
        self.sched.clear();
    }

    fn clear_free(&mut self) {
        self.meta = Vec::new();
        self.bytes = Vec::new();
        self.bytes_used = 0;
        self.sched = Vec::new();
    }

    fn used_bytes(&self) -> usize {
        self.bytes_used
            + core::mem::size_of_val(self.sched.as_slice())
            + core::mem::size_of_val(self.meta.as_slice())
    }

    fn cap_bytes(&self) -> usize {
        self.bytes.capacity()
            + self.sched.capacity() * core::mem::size_of::<Rec>()
            + self.meta.capacity() * core::mem::size_of::<EntryMeta>()
    }

    fn push(&mut self, cap: usize, tag: u8, raw: &[u8], r2s: &[u8], sched: &[Rec]) -> Option<u16> {
        debug_assert!(raw.len() <= 255);
        debug_assert!((1..=256).contains(&r2s.len()));
        debug_assert!((1..=255).contains(&sched.len()));

        let add = raw.len()
            + r2s.len()
            + core::mem::size_of_val(sched)
            + core::mem::size_of::<EntryMeta>();
        if self.meta.len() >= usize::from(u16::MAX) || self.used_bytes() + add > cap {
            return None;
        }
        let raw_off = self.bytes_used;
        let r2s_off = raw_off + raw.len();
        let new_used = r2s_off + r2s.len();
        let want_len = new_used + R2S_LEN;
        if self.bytes.len() < want_len {
            let need = want_len - self.bytes.len();
            let rem = cap.saturating_sub(self.cap_bytes());
            reserve_capped(&mut self.bytes, need, (cap / 8).clamp(1024, 4096), rem);
            self.bytes.resize(want_len, 0);
        }
        self.bytes[raw_off..r2s_off].copy_from_slice(raw);
        self.bytes[r2s_off..new_used].copy_from_slice(r2s);
        self.bytes_used = new_used;

        let sched_off = self.sched.len();
        let rem = cap.saturating_sub(self.cap_bytes());
        reserve_capped(
            &mut self.sched,
            sched.len(),
            (cap / 16).clamp(256, 2048),
            rem,
        );
        self.sched.extend_from_slice(sched);

        let idx = self.meta.len() as u16;
        let rem = cap.saturating_sub(self.cap_bytes());
        reserve_capped(&mut self.meta, 1, (cap / 32).clamp(128, 1024), rem);
        self.meta.push(EntryMeta {
            tag,
            raw_len: raw.len() as u8,
            nsched: sched.len() as u8,
            nranks_m1: (r2s.len() - 1) as u8,
            raw_off: raw_off as u32,
            sched_off: sched_off as u32,
        });
        Some(idx)
    }

    #[inline(always)]
    fn get(&self, idx: u16) -> (&[Rec], &[u8; R2S_LEN]) {
        let m = self.meta[usize::from(idx)];
        let so = m.sched_off as usize;
        let ro = m.raw_off as usize + usize::from(m.raw_len);
        let sched = &self.sched[so..so + usize::from(m.nsched)];
        let r2s: &[u8; R2S_LEN] = (&self.bytes[ro..ro + R2S_LEN]).try_into().unwrap();
        (sched, r2s)
    }

    #[inline(always)]
    fn matches(&self, idx: u16, tag: u8, raw: &[u8]) -> bool {
        let m = self.meta[usize::from(idx)];
        if m.tag != tag || usize::from(m.raw_len) != raw.len() {
            return false;
        }
        let off = m.raw_off as usize;
        &self.bytes[off..off + raw.len()] == raw
    }
}

/// Handle to a cached table entry: `(arena_idx, entry_idx)`.
#[derive(Clone, Copy)]
pub(super) struct CacheRef {
    arena: u8,
    idx: u16,
}

/// Pre-hashed directory location returned on a cache miss so `insert` hashes only once.
#[derive(Clone, Copy)]
pub(super) struct SlotKey {
    base: usize,
    fp32: u32,
}

pub(super) enum Lookup {
    Hit(CacheRef),
    Miss(SlotKey),
}

/// Directory word layout:
/// - bits `0..16`: entry index (`0..u16::MAX`)
/// - bits `16..32`: generation (`0` = empty, `1..=u16::MAX` = live)
/// - bits `32..64`: 32-bit hash fingerprint
#[inline(always)]
fn pack_dir(fp32: u32, epoch: u16, idx: u16) -> u64 {
    (u64::from(fp32) << 32) | (u64::from(epoch) << 16) | u64::from(idx)
}

/// Caller-owned 2-generation compact cache of compiled decode tables.
pub(super) struct TableCache {
    /// 4-way set-associative generational directory, allocated lazily on first insert.
    dir: Box<[u64]>,
    set_mask: usize,
    arenas: [Arena; 2],
    /// Active arena index (`0` or `1`); previous arena is `cur ^ 1`.
    cur: usize,
    /// Generation tag for `cur` (`1..=u16::MAX`).
    cur_gen: u16,
    /// Generation tag for `cur ^ 1` (`0` when `prev` is empty).
    prev_gen: u16,
    target_slots: usize,
    /// Per-arena byte cap (`arena_total / 2`).
    seg_cap: usize,
    cur_full: bool,
}

impl Default for TableCache {
    fn default() -> Self {
        Self::new(0)
    }
}

impl TableCache {
    /// Creates a cache bounded to roughly `max_bytes` (`< 8192` disables caching).
    /// No memory is allocated until the first table is inserted.
    pub(super) fn new(max_bytes: usize) -> Self {
        if max_bytes < MIN_CACHE_BYTES {
            return TableCache {
                dir: Box::new([]),
                set_mask: 0,
                arenas: Default::default(),
                cur: 0,
                cur_gen: 1,
                prev_gen: 0,
                target_slots: 0,
                seg_cap: 0,
                cur_full: false,
            };
        }
        // ~205 B/entry average; size 4-way directory (~6–12% of budget) so sets rarely overflow.
        let target_slots = (max_bytes / 128).clamp(32, 65_536).next_power_of_two();
        let dir_bytes = target_slots * core::mem::size_of::<u64>();
        let arena_total = max_bytes.saturating_sub(dir_bytes).max(4096);
        TableCache {
            dir: Box::new([]),
            set_mask: (target_slots / WAYS) - 1,
            arenas: Default::default(),
            cur: 0,
            cur_gen: 1,
            prev_gen: 0,
            target_slots,
            seg_cap: arena_total / 2,
            cur_full: false,
        }
    }

    #[inline(always)]
    pub(super) fn enabled(&self) -> bool {
        self.target_slots != 0
    }

    /// Rotates generations between blocks if `cur` filled during a previous block.
    #[inline(always)]
    pub(super) fn begin_block(&mut self) {
        if self.cur_full {
            self.rotate();
        }
    }

    #[cold]
    #[inline(never)]
    fn rotate(&mut self) {
        let next_gen = self.cur_gen.wrapping_add(1);
        if next_gen == 0 {
            // Generation wrapped u16::MAX -> 0 (after 65,535 rotations): clear stale tags.
            self.dir.fill(0);
            self.arenas[0].reset();
            self.arenas[1].reset();
            self.cur = 0;
            self.cur_gen = 1;
            self.prev_gen = 0;
            self.cur_full = false;
            return;
        }
        let next = self.cur ^ 1;
        self.arenas[next].reset();
        self.prev_gen = self.cur_gen;
        self.cur_gen = next_gen;
        self.cur = next;
        self.cur_full = false;
    }

    /// Drops all cached tables and releases their backing allocations.
    pub(super) fn clear(&mut self) {
        self.dir = Box::new([]);
        self.arenas[0].clear_free();
        self.arenas[1].clear_free();
        self.cur = 0;
        self.cur_gen = 1;
        self.prev_gen = 0;
        self.cur_full = false;
    }

    /// Looks up `(tag, raw)` in the 4-way generational directory. Hits in `prev` are promoted
    /// into `cur` so hot tables survive rotation; hits in `cur` do zero copying.
    #[inline]
    pub(super) fn lookup(&mut self, tag: u8, raw: &[u8]) -> Lookup {
        let h = hash_key(tag, raw);
        let base = ((h as usize) & self.set_mask) * WAYS;
        let fp32 = (h >> 32) as u32;
        let key = SlotKey { base, fp32 };

        if self.dir.is_empty() {
            return Lookup::Miss(key);
        }

        let cur = self.cur;
        let prev = cur ^ 1;
        let cur_gen = self.cur_gen;
        let prev_gen = self.prev_gen;
        for way in 0..WAYS {
            let w = self.dir[base + way];
            let g = ((w >> 16) & 0xFFFF) as u16;
            if g == 0 || (w >> 32) as u32 != fp32 {
                continue;
            }
            let idx = w as u16;
            if g == cur_gen && self.arenas[cur].matches(idx, tag, raw) {
                if way != 0 {
                    move_to_front(&mut self.dir[base..base + WAYS], way, w);
                }
                return Lookup::Hit(CacheRef {
                    arena: cur as u8,
                    idx,
                });
            }
            if g == prev_gen && self.arenas[prev].matches(idx, tag, raw) {
                return Lookup::Hit(self.hit_prev(base, way, fp32, idx));
            }
        }
        Lookup::Miss(key)
    }

    #[cold]
    fn hit_prev(&mut self, base: usize, way: usize, fp32: u32, idx: u16) -> CacheRef {
        let cur = self.cur;
        let prev = cur ^ 1;
        let (mut arena, mut new_idx, mut epoch) = (prev, idx, self.prev_gen);
        if !self.cur_full {
            let (lo, hi) = self.arenas.split_at_mut(1);
            let (src, dst) = if cur == 1 {
                (&lo[0], &mut hi[0])
            } else {
                (&hi[0], &mut lo[0])
            };
            let m = src.meta[usize::from(idx)];
            let ro = m.raw_off as usize;
            let r2o = ro + usize::from(m.raw_len);
            let so = m.sched_off as usize;
            let raw = &src.bytes[ro..r2o];
            let r2s = &src.bytes[r2o..r2o + usize::from(m.nranks_m1) + 1];
            let sched = &src.sched[so..so + usize::from(m.nsched)];
            if let Some(promoted) = dst.push(self.seg_cap, m.tag, raw, r2s, sched) {
                arena = cur;
                new_idx = promoted;
                epoch = self.cur_gen;
            } else {
                self.cur_full = true;
            }
        }
        let packed = pack_dir(fp32, epoch, new_idx);
        move_to_front(&mut self.dir[base..base + WAYS], way, packed);
        CacheRef {
            arena: arena as u8,
            idx: new_idx,
        }
    }

    /// Inserts a compiled [`Table`] into `cur` using `key` from [`Self::lookup`] and returns
    /// its handle, or `None` if `cur` is full (the caller uses its inline table until
    /// [`Self::begin_block`] rotates generations).
    pub(super) fn insert(
        &mut self,
        key: SlotKey,
        tag: u8,
        raw: &[u8],
        tab: &Table,
    ) -> Option<CacheRef> {
        if self.target_slots == 0 || self.cur_full {
            return None;
        }
        let cur = self.cur;
        let idx = self.arenas[cur].push(
            self.seg_cap,
            tag,
            raw,
            &tab.r2s()[..tab.nranks()],
            tab.recs(),
        );
        let Some(idx) = idx else {
            self.cur_full = true;
            return None;
        };
        if self.dir.is_empty() {
            self.dir = vec![0u64; self.target_slots].into_boxed_slice();
        }
        let cur_gen = self.cur_gen;
        let prev_gen = self.prev_gen;
        let set = &mut self.dir[key.base..key.base + WAYS];
        // Prefer overwriting the first stale/empty slot; otherwise evict the LRU tail.
        let mut victim = WAYS - 1;
        for (i, &w) in set.iter().enumerate() {
            let g = ((w >> 16) & 0xFFFF) as u16;
            if g != cur_gen && (prev_gen == 0 || g != prev_gen) {
                victim = i;
                break;
            }
        }
        move_to_front(set, victim, pack_dir(key.fp32, cur_gen, idx));
        Some(CacheRef {
            arena: cur as u8,
            idx,
        })
    }

    /// Returns the schedule slice and `R2S_LEN`-byte rank-to-symbol array of cached entry `r`.
    #[inline(always)]
    pub(super) fn get(&self, r: CacheRef) -> (&[Rec], &[u8; R2S_LEN]) {
        self.arenas[usize::from(r.arena)].get(r.idx)
    }

    /// Total heap bytes currently allocated by the directory and arenas.
    #[cfg(test)]
    pub(super) fn allocated_bytes(&self) -> usize {
        self.dir.len() * core::mem::size_of::<u64>()
            + self.arenas[0].cap_bytes()
            + self.arenas[1].cap_bytes()
    }
}

#[inline(always)]
fn move_to_front(set: &mut [u64], mut pos: usize, val: u64) {
    while pos > 0 {
        set[pos] = set[pos - 1];
        pos -= 1;
    }
    set[0] = val;
}

/// Fast 64-bit hash over all bytes of `(tag, raw)` (valid serialized tables are 5..=128 bytes).
#[inline(always)]
fn hash_key(tag: u8, raw: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = (u64::from(tag) ^ ((raw.len() as u64) << 8)).wrapping_mul(K);
    let (chunks, rem) = raw.as_chunks::<8>();
    for c in chunks {
        h = (h ^ u64::from_le_bytes(*c)).wrapping_mul(K);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h = (h ^ tail).wrapping_mul(K);
    }
    // SplitMix64 avalanche so both low (set index) and high (fp32) bits mix cleanly.
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_table(seed: u8, nsyms: usize) -> Table {
        let mut lens = [0u8; 256];
        match nsyms {
            1 => lens[usize::from(seed)] = 1,
            256 => lens.fill(8),
            _ => {
                let bits = nsyms.trailing_zeros() as u8;
                let base = usize::from(seed) % (256 - nsyms + 1);
                for i in 0..nsyms {
                    lens[base + i] = bits;
                }
            }
        }
        let mut t = Table::default();
        t.set_lengths(&lens).unwrap();
        t
    }

    fn assert_invariants(c: &TableCache) {
        if c.dir.is_empty() {
            return;
        }
        assert_ne!(c.cur_gen, 0);
        assert_ne!(c.cur_gen, c.prev_gen);
        for &w in &c.dir {
            let g = ((w >> 16) & 0xFFFF) as u16;
            let idx = usize::from(w as u16);
            if g == c.cur_gen {
                assert!(idx < c.arenas[c.cur].meta.len(), "dangling cur entry");
            } else if c.prev_gen != 0 && g == c.prev_gen {
                assert!(idx < c.arenas[c.cur ^ 1].meta.len(), "dangling prev entry");
            }
        }
    }

    #[test]
    fn disabled_and_lazy_clear() {
        for cap in [0, 1, 8191] {
            let c = TableCache::new(cap);
            assert!(!c.enabled());
            assert_eq!(c.allocated_bytes(), 0);
        }
        let mut c = TableCache::new(64 << 10);
        assert!(c.enabled());
        assert_eq!(c.allocated_bytes(), 0);

        let t = build_table(7, 1);
        let raw = [1u8, 2, 3, 4, 5, 6];
        let Lookup::Miss(key) = c.lookup(0x12, &raw) else {
            panic!("expected miss");
        };
        let r = c.insert(key, 0x12, &raw, &t).unwrap();
        let (sched, r2s) = c.get(r);
        assert_eq!(sched.len(), t.recs().len());
        assert_eq!(&r2s[..t.nranks()], &t.r2s()[..t.nranks()]);
        assert!(c.allocated_bytes() > 0);
        assert_invariants(&c);

        c.clear();
        assert_eq!(c.allocated_bytes(), 0);
        assert!(matches!(c.lookup(0x12, &raw), Lookup::Miss(_)));
    }

    #[test]
    fn rotation_promotion_and_budget_bound() {
        let cap = 32 << 10;
        let mut c = TableCache::new(cap);
        let hot_t = build_table(0, 256);
        let mut hot_raw = [0u8; 128];
        hot_raw[32] = 0x88;

        let Lookup::Miss(k) = c.lookup(0x22, &hot_raw) else {
            panic!("expected miss");
        };
        assert!(c.insert(k, 0x22, &hot_raw, &hot_t).is_some());

        for i in 0u32..400 {
            c.begin_block();
            if i % 5 == 0 {
                let Lookup::Hit(r) = c.lookup(0x22, &hot_raw) else {
                    panic!("hot entry lost at step {i}");
                };
                let (sched, r2s) = c.get(r);
                assert_eq!(sched.len(), hot_t.recs().len());
                assert_eq!(&r2s[..hot_t.nranks()], &hot_t.r2s()[..hot_t.nranks()]);
            }
            let t = build_table((i % 192) as u8, 64);
            let mut raw = [0u8; 128];
            raw[16..20].copy_from_slice(&i.to_le_bytes());
            if let Lookup::Miss(key) = c.lookup(0x22, &raw) {
                let _ = c.insert(key, 0x22, &raw, &t);
            }
            if i % 32 == 0 {
                assert_invariants(&c);
            }
        }
        assert_invariants(&c);
        assert!(
            c.allocated_bytes() <= cap + (8 << 10),
            "allocated {} > budget {}",
            c.allocated_bytes(),
            cap
        );
    }

    #[test]
    fn generation_wraparound_clears_stale_entries() {
        let mut c = TableCache::new(32 << 10);
        let t = build_table(3, 16);
        let raw = [9u8; 12];
        let Lookup::Miss(k) = c.lookup(0x03, &raw) else {
            panic!("expected miss");
        };
        assert!(c.insert(k, 0x03, &raw, &t).is_some());
        // Simulate being near u16::MAX and rotating across wraparound.
        c.cur_gen = u16::MAX - 1;
        c.prev_gen = u16::MAX - 2;
        c.rotate(); // cur_gen = u16::MAX
        assert_invariants(&c);
        c.rotate(); // wraps to 0 -> resets cleanly to cur_gen = 1, prev_gen = 0
        assert_eq!((c.cur_gen, c.prev_gen), (1, 0));
        assert_invariants(&c);
        assert!(matches!(c.lookup(0x03, &raw), Lookup::Miss(_)));
    }

    #[test]
    fn code_lens_ascii_keys_do_not_collide() {
        let mut c = TableCache::new(128 << 10);
        let t = build_table(0, 128);
        let mut keys = Vec::new();
        for i in 0u16..64 {
            c.begin_block();
            let mut raw = [0u8; 128];
            raw[20..22].copy_from_slice(&i.to_le_bytes());
            raw[40] = (i & 0xFF) as u8 ^ 0x5A;
            if let Lookup::Miss(k) = c.lookup(0x22, &raw) {
                assert!(c.insert(k, 0x22, &raw, &t).is_some());
            }
            keys.push(raw);
        }
        let hits = keys
            .iter()
            .filter(|raw| matches!(c.lookup(0x22, raw.as_slice()), Lookup::Hit(_)))
            .count();
        assert_eq!(hits, keys.len(), "ASCII CODE_LENS keys collided in cache");
    }
}
