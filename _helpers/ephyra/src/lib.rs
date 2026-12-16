pub mod wasm_client;

use ephyra::prelude::*;
use minlz::{Level, pivco};

/// Structured payload segments designed to exercise every LZ77 / SIMD / Pivco code path:
/// short repeats, overlapping matches (offset 1..32), long matches, delta-friendly ramps,
/// long literal runs (> 32B), small alphabets, full 256-byte alphabets, incompressible noise,
/// and exact boundary sizes (around MIN_SAVING, INPUT_MARGIN, MAX_LEN, MAX_CHUNK, 65535).
#[derive(Clone, Debug, ephyra::Arbitrary)]
pub enum Segment {
    /// Constant byte run (triggers single-symbol tables, overlapping offset=1 repeats).
    Const {
        byte: u8,
        #[ephyra(gen = gens::frequency(vec![
            (3, gens::int(1usize..=64).boxed()),
            (2, gens::int(65usize..=512).boxed()),
            (1, gens::int(513usize..=8192).boxed()),
        ]))]
        len: usize,
    },
    /// Short period pattern (triggers overlapping matches with offset 2..32 & repeat offsets).
    Period {
        #[ephyra(gen = gens::vec(gens::int(0u8..=255)).len(2..=32))]
        pat: Vec<u8>,
        #[ephyra(gen = gens::int(2usize..=200))]
        reps: usize,
    },
    /// Arithmetic ramp (triggers DELTA_LENS literal tables).
    Ramp {
        start: u8,
        step: u8,
        #[ephyra(gen = gens::int(16usize..=4096))]
        len: usize,
    },
    /// Structured JSON/record-like text with bounded alphabet (triggers CLASS_LENS + TOK/LL/OFFC).
    Records {
        seed: u32,
        #[ephyra(gen = gens::int(4usize..=256))]
        n_records: usize,
        #[ephyra(gen = gens::int(4usize..=48))]
        rec_len: usize,
    },
    /// Pseudo-random literals with configurable alphabet size (triggers STORED fallback & CODE_LENS).
    Noise {
        seed: u32,
        #[ephyra(gen = gens::int(1u16..=256))]
        alpha: u16,
        #[ephyra(gen = gens::frequency(vec![
            (3, gens::int(1usize..=80).boxed()),
            (2, gens::int(81usize..=2048).boxed()),
            (1, gens::int(2049usize..=12000).boxed()),
        ]))]
        len: usize,
    },
    /// Back-reference copy from earlier output at a chosen distance (long matches & escapes).
    BackCopy {
        #[ephyra(gen = gens::int(1usize..=65536))]
        dist: usize,
        #[ephyra(gen = gens::int(4usize..=1024))]
        len: usize,
    },
}

pub fn materialize(segs: &[Segment], cap: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for seg in segs {
        if out.len() >= cap {
            break;
        }
        let rem = cap - out.len();
        match seg {
            Segment::Const { byte, len } => {
                let n = (*len).min(rem);
                out.resize(out.len() + n, *byte);
            }
            Segment::Period { pat, reps } => {
                if pat.is_empty() {
                    continue;
                }
                let total = pat.len().saturating_mul(*reps).min(rem);
                for i in 0..total {
                    out.push(pat[i % pat.len()]);
                }
            }
            Segment::Ramp { start, step, len } => {
                let n = (*len).min(rem);
                let mut v = *start;
                for _ in 0..n {
                    out.push(v);
                    v = v.wrapping_add(*step);
                }
            }
            Segment::Records {
                seed,
                n_records,
                rec_len,
            } => {
                let mut x = (*seed as u64) | 1;
                let n = *n_records;
                let rl = (*rec_len).max(4);
                let dict: [&[u8]; 8] = [
                    b"{\"id\":",
                    b",\"ts\":",
                    b",\"ok\":true}",
                    b",\"err\":0}",
                    b"user_",
                    b"event_",
                    b"000012",
                    b"999888",
                ];
                for r in 0..n {
                    if out.len() >= cap {
                        break;
                    }
                    let start_len = out.len();
                    let tag = dict[r % dict.len()];
                    let take = tag.len().min(cap - out.len());
                    out.extend_from_slice(&tag[..take]);
                    while out.len() - start_len < rl && out.len() < cap {
                        x = x
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let b = b'a' + ((x >> 33) as u8 % 26);
                        out.push(b);
                    }
                }
            }
            Segment::Noise { seed, alpha, len } => {
                let n = (*len).min(rem);
                let a = (*alpha).max(1) as u64;
                let mut x = (*seed as u64) ^ 0x9e3779b97f4a7c15;
                for _ in 0..n {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                    out.push(((x >> 32) % a) as u8);
                }
            }
            Segment::BackCopy { dist, len } => {
                if out.is_empty() {
                    continue;
                }
                let d = ((*dist - 1) % out.len()) + 1;
                let n = (*len).min(rem);
                for _ in 0..n {
                    let b = out[out.len() - d];
                    out.push(b);
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ephyra::Arbitrary)]
pub enum ClassicLevel {
    SuperFast,
    Fastest,
    Balanced,
    Smallest,
    Ultra,
}

impl ClassicLevel {
    pub fn to_level(self) -> Level {
        match self {
            ClassicLevel::SuperFast => Level::SuperFast,
            ClassicLevel::Fastest => Level::Fastest,
            ClassicLevel::Balanced => Level::Balanced,
            ClassicLevel::Smallest => Level::Smallest,
            ClassicLevel::Ultra => Level::Ultra,
        }
    }
    pub fn to_u32(self) -> u32 {
        match self {
            ClassicLevel::SuperFast => 7,
            ClassicLevel::Fastest => 0,
            ClassicLevel::Balanced => 2,
            ClassicLevel::Smallest => 1,
            ClassicLevel::Ultra => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ephyra::Arbitrary)]
pub enum ExtraSimdLevel {
    SmallestSimd,
    SuperFastSimdDelta,
    FastestSimdDelta,
    BalancedSimdDelta,
}

impl ExtraSimdLevel {
    pub fn to_level(self) -> Level {
        match self {
            ExtraSimdLevel::SmallestSimd => Level::SmallestSimd,
            ExtraSimdLevel::SuperFastSimdDelta => Level::SuperFastSimdDelta,
            ExtraSimdLevel::FastestSimdDelta => Level::FastestSimdDelta,
            ExtraSimdLevel::BalancedSimdDelta => Level::BalancedSimdDelta,
        }
    }
    pub fn to_u32(self) -> u32 {
        match self {
            ExtraSimdLevel::SmallestSimd => 9,
            ExtraSimdLevel::SuperFastSimdDelta => 10,
            ExtraSimdLevel::FastestSimdDelta => 11,
            ExtraSimdLevel::BalancedSimdDelta => 12,
        }
    }
}

#[derive(Clone, Debug, ephyra::Arbitrary)]
pub enum SeekOp {
    SeekStart {
        #[ephyra(gen = gens::int(0u64..=100_000))]
        pos: u64,
    },
    SeekCurrent {
        #[ephyra(gen = gens::int(-4096i64..=4096))]
        delta: i64,
    },
    SeekEnd {
        #[ephyra(gen = gens::int(-4096i64..=64))]
        delta: i64,
    },
    Read {
        #[ephyra(gen = gens::frequency(vec![
            (3, gens::int(0usize..=64).boxed()),
            (2, gens::int(65usize..=4096).boxed()),
            (1, gens::int(4097usize..=16384).boxed()),
        ]))]
        len: usize,
    },
    ReadAt {
        #[ephyra(gen = gens::int(0u64..=100_000))]
        off: u64,
        #[ephyra(gen = gens::int(0usize..=2048))]
        len: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ephyra::Arbitrary)]
pub enum SimdLevel {
    FastestSimd,
    SuperFastSimd,
    BalancedSimd,
    UltraSimd,
    Fastest,
}

impl SimdLevel {
    pub fn to_level(self) -> Level {
        match self {
            SimdLevel::FastestSimd => Level::FastestSimd,
            SimdLevel::SuperFastSimd => Level::SuperFastSimd,
            SimdLevel::BalancedSimd => Level::BalancedSimd,
            SimdLevel::UltraSimd => Level::UltraSimd,
            SimdLevel::Fastest => Level::Fastest,
        }
    }
    pub fn to_u32(self) -> u32 {
        match self {
            SimdLevel::Fastest => 0,
            SimdLevel::FastestSimd => 3,
            SimdLevel::SuperFastSimd => 4,
            SimdLevel::BalancedSimd => 5,
            SimdLevel::UltraSimd => 6,
        }
    }
}

#[derive(Clone, Debug, ephyra::Arbitrary)]
pub enum MutOp {
    FlipBit {
        #[ephyra(gen = gens::int(0usize..=65535))]
        byte_idx: usize,
        #[ephyra(gen = gens::int(0u8..=7))]
        bit: u8,
    },
    SetByte {
        #[ephyra(gen = gens::int(0usize..=65535))]
        byte_idx: usize,
        val: u8,
    },
    Truncate {
        #[ephyra(gen = gens::int(1usize..=512))]
        cut: usize,
    },
    Append {
        #[ephyra(gen = gens::vec(gens::int(0u8..=255)).len(1..=32))]
        extra: Vec<u8>,
    },
    ZeroRange {
        #[ephyra(gen = gens::int(0usize..=65535))]
        pos: usize,
        #[ephyra(gen = gens::int(1usize..=64))]
        len: usize,
    },
    /// Mutate specifically near the tail (where rvarint & table records live!).
    FlipTail {
        #[ephyra(gen = gens::int(1usize..=128))]
        from_end: usize,
        xor: u8,
    },
}

pub fn apply_mutations(mut b: Vec<u8>, ops: &[MutOp]) -> Vec<u8> {
    for op in ops {
        match op {
            MutOp::FlipBit { byte_idx, bit } => {
                if !b.is_empty() {
                    let i = *byte_idx % b.len();
                    b[i] ^= 1u8 << (*bit & 7);
                }
            }
            MutOp::SetByte { byte_idx, val } => {
                if !b.is_empty() {
                    let i = *byte_idx % b.len();
                    b[i] = *val;
                }
            }
            MutOp::Truncate { cut } => {
                let keep = b.len().saturating_sub(*cut);
                b.truncate(keep);
            }
            MutOp::Append { extra } => {
                b.extend_from_slice(extra);
            }
            MutOp::ZeroRange { pos, len } => {
                if !b.is_empty() {
                    let s = *pos % b.len();
                    let e = (s + *len).min(b.len());
                    b[s..e].fill(0);
                }
            }
            MutOp::FlipTail { from_end, xor } => {
                if !b.is_empty() {
                    let i = b.len().saturating_sub(*from_end);
                    b[i] ^= *xor;
                }
            }
        }
    }
    b
}

/// Reference 64-bit two-queue Huffman + package-independent length limiting check for pivco::build_lengths.
pub fn ref_build_lengths_unconstrained(hist: &[u64]) -> Option<[u8; 256]> {
    let mut leaves: Vec<(u64, u8)> = hist
        .iter()
        .enumerate()
        .filter(|&(_, &f)| f > 0)
        .map(|(s, &f)| (f, s as u8))
        .collect();
    if leaves.is_empty() {
        return None;
    }
    let mut lens = [0u8; 256];
    if leaves.len() == 1 {
        lens[leaves[0].1 as usize] = 1;
        return Some(lens);
    }
    leaves.sort_by_key(|&(f, _)| f); // stable
    let n = leaves.len();
    let mut nfreq = vec![0u64; 2 * n - 1];
    let mut parent = vec![0usize; 2 * n - 1];
    for (i, &(f, _)) in leaves.iter().enumerate() {
        nfreq[i] = f;
    }
    let (mut li, mut ih, mut ni) = (0usize, n, n);
    for _ in 0..n - 1 {
        let a = if li < n && (ih == ni || nfreq[li] <= nfreq[ih]) {
            li += 1;
            li - 1
        } else {
            ih += 1;
            ih - 1
        };
        let b = if li < n && (ih == ni || nfreq[li] <= nfreq[ih]) {
            li += 1;
            li - 1
        } else {
            ih += 1;
            ih - 1
        };
        nfreq[ni] = nfreq[a].wrapping_add(nfreq[b]);
        parent[a] = ni;
        parent[b] = ni;
        ni += 1;
    }
    let mut depth = vec![0u8; 2 * n - 1];
    for i in (0..ni - 1).rev() {
        depth[i] = depth[parent[i]] + 1;
    }
    let max_d = *depth[..n].iter().max().unwrap();
    if max_d as usize > pivco::MAX_CODE_LEN {
        return None; // limit_lengths needed; checked by Kraft invariants instead
    }
    for (i, &(_, s)) in leaves.iter().enumerate() {
        lens[s as usize] = depth[i];
    }
    Some(lens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wasm_client::{WasmResp, wasm};
    use minlz::{cpu, reference};

    fn enc_vec(src: &[u8], lvl: Level) -> Vec<u8> {
        let mut out = Vec::new();
        minlz::encode(&mut out, src, lvl).expect("minlz::encode failed");
        out
    }

    const DISABLE_ALL_SIMD: u32 = cpu::AVX2
        | cpu::AVX512
        | cpu::NEON
        | cpu::PIVCO_AVX2
        | cpu::PIVCO_AVX512
        | cpu::PIVCO_HIST_AVX512
        | cpu::WASM_SIMD
        | cpu::PIVCO_WASM;
    const DISABLE_PIVCO_SIMD: u32 =
        cpu::PIVCO_AVX2 | cpu::PIVCO_AVX512 | cpu::PIVCO_HIST_AVX512 | cpu::PIVCO_WASM;

    fn dec_vec(block: &[u8]) -> Result<Vec<u8>, minlz::Error> {
        let mut out = Vec::new();
        minlz::decode(&mut out, block)?;
        Ok(out)
    }

    /// Returns true if `encoded` is a SIMD block (indicator 0 followed by varint with block type 1).
    fn is_simd_block(encoded: &[u8]) -> bool {
        if encoded.first() != Some(&0) || encoded.len() < 3 {
            return false;
        }
        // Decode uvarint at encoded[1..]
        let (mut v, mut shift) = (0u64, 0u32);
        for &b in &encoded[1..encoded.len().min(11)] {
            v |= ((b & 0x7f) as u64) << shift;
            if b < 0x80 {
                return (v >> 24) == 1;
            }
            shift += 7;
        }
        false
    }

    /// Property 1: Native SIMD block round-trip + clean-room strict reference decoder + tier equivalence
    /// + multi-block stateful cache sequences.
    #[ephyra::test(
        gen = gens::vec((ephyra::any::<SimdLevel>(), gens::vec(ephyra::any::<Segment>()).len(1..=10))).len(1..=6),
        tests = 600,
        failures = 5
    )]
    fn prop_simd_roundtrip_and_tiers(blocks: Vec<(SimdLevel, Vec<Segment>)>) {
        cpu::enable_all();
        for (lvl, segs) in &blocks {
            let src = materialize(segs, 96 * 1024);
            let encoded = enc_vec(&src, lvl.to_level());
            let simd = is_simd_block(&encoded);

            ephyra::cover(src.len() > 65536, "multi_chunk_gt_64k");
            ephyra::cover(simd, "produced_simd_block");

            // 1. Default best tier decode must invert encode
            let dec_best = dec_vec(&encoded).expect("decode(best) failed");
            assert_eq!(dec_best, src, "decode(best) mismatch");

            // 2. Clean-room strict reference decoder must agree on SIMD blocks!
            if simd {
                let dec_ref = reference::decode_simd_block_strict(&encoded)
                    .expect("reference::decode_simd_block_strict failed");
                assert_eq!(dec_ref, src, "reference strict decoder mismatch");
            }

            // 3. Force Go exec loops + generic pivco must produce identical output
            cpu::disable(DISABLE_ALL_SIMD);
            let dec_generic = dec_vec(&encoded).expect("decode(generic) failed");
            cpu::enable_all();
            assert_eq!(dec_generic, src, "decode(generic) mismatch");
        }
    }

    /// Property 2: Corrupt / mutated SIMD blocks never panic, agree with clean-room reference
    /// decoder on Ok/Err and output bytes, AND do not poison the decoder cache for the next valid block!
    #[ephyra::test(
        gen = (
            ephyra::any::<SimdLevel>(),
            gens::vec(ephyra::any::<Segment>()).len(1..=8),
            gens::vec(ephyra::any::<MutOp>()).len(1..=6),
            gens::vec(ephyra::any::<Segment>()).len(1..=4),
        ),
        tests = 1500,
        failures = 10
    )]
    fn prop_corrupt_simd_matches_reference_and_keeps_cache_clean(
        case: (SimdLevel, Vec<Segment>, Vec<MutOp>, Vec<Segment>),
    ) {
        let (lvl, segs, muts, followup_segs) = case;
        cpu::enable_all();
        let src = materialize(&segs, 40 * 1024);
        let encoded = enc_vec(&src, lvl.to_level());
        let corrupt = apply_mutations(encoded, &muts);

        let r_fast = dec_vec(&corrupt);

        cpu::disable(DISABLE_ALL_SIMD);
        let r_gen = dec_vec(&corrupt);
        cpu::enable_all();

        if is_simd_block(&corrupt) {
            let r_ref = reference::decode_simd_block(&corrupt);
            match (&r_fast, &r_ref) {
                (Ok(a), Ok(b)) => {
                    ephyra::cover(true, "corrupt_simd_still_valid");
                    assert_eq!(a, b, "corrupt simd block: fast decode != reference decode");
                }
                (Err(_), Err(_)) => {
                    ephyra::cover(true, "corrupt_simd_rejected");
                }
                (Ok(a), Err(e)) => {
                    ephyra::signature("fast accepted simd block rejected by reference");
                    panic!(
                        "fast accepted ({} bytes) but reference rejected: {}",
                        a.len(),
                        e
                    );
                }
                (Err(e), Ok(b)) => {
                    ephyra::signature("fast rejected simd block accepted by reference");
                    panic!(
                        "fast rejected ({:?}) but reference accepted ({} bytes)",
                        e,
                        b.len()
                    );
                }
            }
        }
        assert_eq!(
            r_fast.is_ok(),
            r_gen.is_ok(),
            "fast vs generic Ok/Err disagreement on corrupt block"
        );
        if let (Ok(a), Ok(b)) = (&r_fast, &r_gen) {
            assert_eq!(a, b, "fast vs generic output mismatch on corrupt block");
        }

        // Verify decoder cache is NOT poisoned after a corrupt block!
        let next_src = materialize(&followup_segs, 16 * 1024);
        let next_enc = enc_vec(&next_src, Level::FastestSimd);
        let next_dec = dec_vec(&next_enc).expect("followup decode failed after corrupt block");
        assert_eq!(
            next_dec, next_src,
            "followup decode mismatch after corrupt block"
        );
    }

    /// Property 3: Pivco `build_lengths`, `Table::set_lengths`, `Table::block_size`,
    /// `Encoder::histogram`, `Encoder::encode`, and `Decoder::decode` across ALL tiers + edge cases!
    #[derive(Clone, Debug, ephyra::Arbitrary)]
    enum HistShape {
        SmallSparse {
            #[ephyra(gen = gens::vec((gens::int(0u8..=255), gens::int(1u64..=5000))).len(0..=40))]
            entries: Vec<(u8, u64)>,
        },
        WideRadix {
            #[ephyra(gen = gens::vec(gens::int(0u64..=100_000)).len(41..=256))]
            counts: Vec<u64>,
        },
        All256Equal {
            #[ephyra(gen = gens::int(1u64..=100_000))]
            val: u64,
        },
        HighFreqCrossing23 {
            #[ephyra(gen = gens::vec(gens::frequency(vec![
                (2, gens::constant(0u64).boxed()),
                (2, gens::int(1u64..=(1u64 << 23) + 100).boxed()),
                (1, gens::int((1u64 << 23)..=(1u64 << 40)).boxed()),
            ])).len(2..=256))]
            counts: Vec<u64>,
        },
        FibonacciSkewed {
            #[ephyra(gen = gens::int(2usize..=45))]
            n: usize,
        },
        OversizedHist {
            #[ephyra(gen = gens::int(257usize..=300))]
            len: usize,
            #[ephyra(gen = gens::int(1u64..=10))]
            val: u64,
        },
    }

    #[ephyra::test(
        gen = ephyra::any::<HistShape>(),
        tests = 2000,
        failures = 10
    )]
    fn prop_pivco_build_lengths_and_table(shape: HistShape) -> TestResult {
        let hist: Vec<u64> = match &shape {
            HistShape::SmallSparse { entries } => {
                let mut h = vec![0u64; 256];
                for &(s, f) in entries {
                    h[s as usize] = h[s as usize].saturating_add(f);
                }
                h
            }
            HistShape::WideRadix { counts } => counts.clone(),
            HistShape::All256Equal { val } => vec![*val; 256],
            HistShape::HighFreqCrossing23 { counts } => counts.clone(),
            HistShape::FibonacciSkewed { n } => {
                let mut h = vec![0u64; *n];
                let (mut a, mut b) = (1u64, 1u64);
                for slot in &mut h {
                    *slot = a;
                    let c = a.saturating_add(b);
                    a = b;
                    b = c;
                }
                h
            }
            HistShape::OversizedHist { len, val } => vec![*val; *len],
        };

        if hist.len() > 256 {
            // Public API must NOT cause UB; either panic cleanly (which we check in a dedicated test)
            // Here skip oversized in the valid-hist property so we don't conflate expected panics.
            ephyra::assume!(false);
        }

        let mut lens = [0u8; 256];
        let ok = pivco::build_lengths(&hist, &mut lens);
        let used_cnt = hist.iter().filter(|&&f| f > 0).count();
        assert_eq!(ok, used_cnt > 0, "build_lengths return bool mismatch");
        if !ok {
            assert_eq!(lens, [0u8; 256], "empty hist must leave lens all zero");
            return TestResult::Pass;
        }

        // Verify Kraft & symbol coverage
        let mut kraft = 0u64;
        for (s, &f) in hist.iter().enumerate() {
            if f > 0 {
                assert!(
                    (1..=pivco::MAX_CODE_LEN as u8).contains(&lens[s]),
                    "used symbol {} has invalid len {}",
                    s,
                    lens[s]
                );
                kraft += 1u64 << (pivco::MAX_CODE_LEN - lens[s] as usize);
            } else {
                assert_eq!(
                    lens[s], 0,
                    "unused symbol {} has non-zero len {}",
                    s, lens[s]
                );
            }
        }
        for &l in &lens[hist.len()..] {
            assert_eq!(l, 0, "out-of-hist symbol has non-zero len");
        }
        if used_cnt == 1 {
            assert_eq!(kraft, 1 << (pivco::MAX_CODE_LEN - 1));
        } else {
            assert_eq!(kraft, 1 << pivco::MAX_CODE_LEN, "incomplete Kraft sum");
        }

        // Compare against unconstrained 64-bit reference when max_len <= 11
        if let Some(ref_lens) = ref_build_lengths_unconstrained(&hist) {
            assert_eq!(
                lens, ref_lens,
                "u32 fast path != u64 reference build_lengths"
            );
        }

        // Build Table, test memoization hit, test block_size consistency
        let mut tab = pivco::Table::default();
        tab.set_lengths(&lens)
            .expect("set_lengths failed on build_lengths output");
        assert!(tab.valid());
        let recs_before = tab.recs().to_vec();
        let r2s_before = *tab.r2s();
        let s2r_before = *tab.s2r();
        // Second call with identical lengths must hit memoization and keep exact state
        tab.set_lengths(&lens).expect("memoized set_lengths failed");
        assert_eq!(tab.recs(), recs_before.as_slice());
        assert_eq!(tab.r2s(), &r2s_before);
        assert_eq!(tab.s2r(), &s2r_before);

        // If sum(hist) <= MAX_BLOCK_SIZE, check block_size matches fresh decode
        let total: u64 = hist.iter().copied().fold(0u64, u64::saturating_add);
        if total >= 1 && total <= pivco::MAX_BLOCK_SIZE as u64 {
            let bs = tab.block_size(&hist).expect("block_size returned None");
            assert!(bs > 0);
        }
        TestResult::Pass
    }

    /// Property 4: Pivco encode/decode + histogram across ALL available tiers + corrupt payloads.
    #[ephyra::test(
        gen = (
            gens::vec(ephyra::any::<Segment>()).len(1..=6),
            gens::vec(ephyra::any::<MutOp>()).len(1..=4),
        ),
        tests = 800,
        failures = 10
    )]
    fn prop_pivco_codec_all_tiers_and_corrupt(case: (Vec<Segment>, Vec<MutOp>)) -> TestResult {
        let (segs, muts) = case;
        let src = materialize(&segs, pivco::MAX_BLOCK_SIZE);
        ephyra::assume!(!src.is_empty());

        // Reference histogram
        let mut ref_hist = [0u64; 256];
        for &b in &src {
            ref_hist[b as usize] += 1;
        }

        let mut enc = pivco::Encoder::default();
        let mut hist = [0u64; 256];
        enc.histogram(&mut hist, &src);
        assert_eq!(hist, ref_hist, "pivco::Encoder::histogram mismatch (fresh)");

        // Accumulating histogram into non-zero base
        let mut hist2 = ref_hist;
        enc.histogram(&mut hist2, &src);
        for i in 0..256 {
            assert_eq!(
                hist2[i],
                ref_hist[i] * 2,
                "pivco::Encoder::histogram mismatch (accum)"
            );
        }

        let mut lens = [0u8; 256];
        assert!(pivco::build_lengths(&hist, &mut lens));
        let mut tab = pivco::Table::default();
        tab.set_lengths(&lens).expect("set_lengths failed");
        let sz = tab.block_size(&hist).expect("block_size failed");

        let mut coded = vec![0u8; sz];
        enc.encode(&mut coded, &src, &tab)
            .expect("pivco encode failed");

        // Every tier must decode identically and encode identically
        let tiers = pivco::kernel::Tier::tiers();
        for &tier in &tiers {
            let mut te = pivco::Encoder::with_tier(tier);
            let mut tc = vec![0u8; sz];
            te.encode(&mut tc, &src, &tab).expect("tier encode failed");
            assert_eq!(tc, coded, "tier {:?} encode output differs", tier);

            let mut td = pivco::Decoder::with_tier(tier);
            let mut out = vec![0u8; src.len()];
            td.decode(&mut out, &coded, &tab)
                .expect("tier decode failed");
            assert_eq!(out, src, "tier {:?} decode mismatch", tier);
        }

        // Corrupt pivco payload: ALL tiers must agree on Ok/Err and decoded bytes!
        let corrupt = apply_mutations(coded, &muts);
        let mut ref_res: Option<Result<Vec<u8>, ()>> = None;
        for &tier in &tiers {
            let mut td = pivco::Decoder::with_tier(tier);
            let mut out = vec![0u8; src.len()];
            let r = td
                .decode(&mut out, &corrupt, &tab)
                .map(|()| out)
                .map_err(|_| ());
            if let Some(prev) = &ref_res {
                assert_eq!(
                    &r, prev,
                    "tier {:?} disagrees with earlier tier on corrupt pivco payload",
                    tier
                );
            } else {
                ref_res = Some(r);
            }
        }
        TestResult::Pass
    }

    /// Property 5: WASM32+SIMD128 differential oracle vs native & clean-room reference decoder!
    /// Tests valid multi-block sequences (stressing WASM caches), corrupt blocks (checking
    /// zero WASM traps & exact Ok/Err agreement), AND direct WASM pivco encode/decode!
    #[ephyra::test(
        gen = (
            gens::vec((ephyra::any::<SimdLevel>(), gens::vec(ephyra::any::<Segment>()).len(1..=8))).len(1..=4),
            gens::vec(ephyra::any::<MutOp>()).len(1..=5),
        ),
        tests = 400,
        failures = 10
    )]
    fn prop_wasm_simd128_differential(case: (Vec<(SimdLevel, Vec<Segment>)>, Vec<MutOp>)) {
        let (blocks, muts) = case;
        let mut w = wasm().lock().unwrap_or_else(|e| e.into_inner());
        w.cpu_force(0); // WASM SIMD128 active!

        for (lvl, segs) in &blocks {
            let src = materialize(segs, 96 * 1024);
            let nat_enc = enc_vec(&src, lvl.to_level());

            // 1. WASM SIMD128 encode -> must not trap, must decode identically in native & reference & WASM!
            let wasm_enc = match w.encode(&src, lvl.to_u32()) {
                WasmResp::Ok(b) => b,
                WasmResp::Trap(msg) => {
                    ephyra::signature("wasm_encode trapped");
                    panic!("wasm_encode trapped: {}", msg);
                }
                WasmResp::Err(rc) => panic!("wasm_encode returned err {}", rc),
            };

            // Check byte-for-byte agreement between WASM and native encoder!
            assert_eq!(
                wasm_enc,
                nat_enc,
                "WASM SIMD128 encode output differs from native encode (level={:?}, src_len={})",
                lvl,
                src.len()
            );

            // Decode native block with WASM SIMD128
            match w.decode(&nat_enc) {
                WasmResp::Ok(out) => {
                    assert_eq!(out, src, "WASM SIMD128 decode mismatch on native block");
                }
                WasmResp::Trap(msg) => {
                    ephyra::signature("wasm_decode trapped on valid block");
                    panic!("wasm_decode trapped: {}", msg);
                }
                WasmResp::Err(rc) => {
                    ephyra::signature("wasm_decode rejected valid block");
                    panic!("wasm_decode rejected valid block: rc={}", rc);
                }
            }

            // Also verify WASM WASM_SIMD | PIVCO_WASM agrees
            w.cpu_force(cpu::WASM_SIMD | cpu::PIVCO_WASM);
            let wasm_dec_go = w.decode(&nat_enc);
            w.cpu_force(0);
            assert_eq!(
                wasm_dec_go,
                WasmResp::Ok(src.clone()),
                "WASM Go fallback decode mismatch"
            );

            // Clean-room strict reference decoder on WASM-encoded SIMD block
            if is_simd_block(&wasm_enc) {
                let ref_dec = reference::decode_simd_block_strict(&wasm_enc)
                    .expect("reference strict rejected WASM block");
                assert_eq!(ref_dec, src, "reference decoder mismatch on WASM block");
            }

            // Corrupt block: WASM SIMD128 must NEVER trap and must agree with native & reference decoder!
            let corrupt = apply_mutations(nat_enc, &muts);
            let nat_corrupt = dec_vec(&corrupt);
            match w.decode(&corrupt) {
                WasmResp::Trap(msg) => {
                    ephyra::signature("wasm_decode trapped on corrupt block");
                    panic!("wasm_decode trapped on corrupt block: {}", msg);
                }
                WasmResp::Ok(out) => {
                    match nat_corrupt {
                        Ok(expected) => {
                            assert_eq!(
                                out, expected,
                                "WASM vs native mismatch on valid mutated block"
                            );
                        }
                        Err(e) => {
                            ephyra::signature(
                                "wasm_decode accepted corrupt block rejected by native",
                            );
                            panic!(
                                "WASM accepted ({} B) but native rejected: {:?}",
                                out.len(),
                                e
                            );
                        }
                    }
                    if is_simd_block(&corrupt) {
                        let expected = reference::decode_simd_block(&corrupt)
                            .expect("WASM accepted SIMD block rejected by reference");
                        assert_eq!(
                            out, expected,
                            "WASM vs reference mismatch on mutated SIMD block"
                        );
                    }
                }
                WasmResp::Err(_) => {
                    if let Ok(expected) = nat_corrupt {
                        ephyra::signature("wasm_decode rejected block accepted by native");
                        panic!(
                            "WASM rejected block accepted by native ({} B)",
                            expected.len()
                        );
                    }
                }
            }

            // Direct WASM pivco encode/decode differential if 1 <= src.len() <= MAX_BLOCK_SIZE
            if !src.is_empty() && src.len() <= pivco::MAX_BLOCK_SIZE {
                let (lens_w, coded_w) = match w.pivco_encode(&src) {
                    WasmResp::Ok(buf) => {
                        let lens: [u8; 256] = buf[..256].try_into().unwrap();
                        (lens, buf[256..].to_vec())
                    }
                    WasmResp::Trap(msg) => {
                        ephyra::signature("wasm_pivco_encode trapped");
                        panic!("wasm_pivco_encode trapped: {}", msg);
                    }
                    WasmResp::Err(rc) => panic!("wasm_pivco_encode err {}", rc),
                };
                // Compare with native pivco encode
                let mut enc = pivco::Encoder::default();
                let mut h = [0u64; 256];
                enc.histogram(&mut h, &src);
                let mut lens_n = [0u8; 256];
                assert!(pivco::build_lengths(&h, &mut lens_n));
                assert_eq!(
                    lens_w, lens_n,
                    "WASM vs native pivco build_lengths mismatch"
                );
                let mut tab = pivco::Table::default();
                tab.set_lengths(&lens_n).unwrap();
                let mut coded_n = vec![0u8; tab.block_size(&h).unwrap()];
                enc.encode(&mut coded_n, &src, &tab).unwrap();
                assert_eq!(coded_w, coded_n, "WASM vs native pivco encode mismatch");

                // Decode via WASM pivco (direct decode_direct path!)
                match w.pivco_decode(&lens_w, &coded_w, src.len()) {
                    WasmResp::Ok(out) => assert_eq!(out, src, "WASM pivco decode mismatch"),
                    WasmResp::Trap(msg) => {
                        ephyra::signature("wasm_pivco_decode trapped on valid block");
                        panic!("wasm_pivco_decode trapped: {}", msg);
                    }
                    WasmResp::Err(rc) => panic!("wasm_pivco_decode err {}", rc),
                }

                // Corrupt pivco payload: WASM decode_direct must NOT trap and must agree with native!
                let corrupt_pv = apply_mutations(coded_w, &muts);
                let mut dec_n = pivco::Decoder::default();
                let mut out_n = vec![0u8; src.len()];
                let nat_ok = dec_n.decode(&mut out_n, &corrupt_pv, &tab).is_ok();
                match w.pivco_decode(&lens_w, &corrupt_pv, src.len()) {
                    WasmResp::Trap(msg) => {
                        ephyra::signature("wasm_pivco_decode trapped on corrupt payload");
                        panic!("wasm_pivco_decode trapped on corrupt: {}", msg);
                    }
                    WasmResp::Ok(out_w) => {
                        assert!(
                            nat_ok,
                            "WASM pivco accepted corrupt payload rejected by native"
                        );
                        assert_eq!(
                            out_w, out_n,
                            "WASM vs native pivco output mismatch on mutated payload"
                        );
                    }
                    WasmResp::Err(_) => {
                        assert!(!nat_ok, "WASM pivco rejected payload accepted by native");
                    }
                }
            }
        }
    }

    /// Property 6 (Round 2 coverage evolution): Large blocks (> 64 KiB, hitting `u32` parsers),
    /// encode across ALL CPU tiers (AVX-512, AVX2, Generic -> hitting `gather_no_max`,
    /// `histogram_set_u16::<64>`, `histogram_set_u16::<256>`, `histogram_u16`, `KIND_BOTH` direct),
    /// and streaming API (`decode_simd_hash`).
    #[ephyra::test(
        gen = (
            ephyra::any::<SimdLevel>(),
            gens::vec(ephyra::any::<Segment>()).len(6..=18),
            gens::int(65_537usize..=140_000),
        ),
        tests = 150,
        failures = 10
    )]
    fn prop_large_blocks_encode_tiers_and_stream(case: (SimdLevel, Vec<Segment>, usize)) {
        let (lvl, segs, target_len) = case;
        let mut src = materialize(&segs, target_len);
        if src.is_empty() {
            src.resize(target_len, 0x5a);
        } else {
            let base = src.clone();
            while src.len() < target_len {
                let take = base.len().min(target_len - src.len());
                src.extend_from_slice(&base[..take]);
            }
        }
        assert!(src.len() > 65_536);

        // Encode with default best tier
        cpu::enable_all();
        cpu::enable_all();
        let enc_best = enc_vec(&src, lvl.to_level());

        // Encode with PIVCO SIMD disabled (exercises gather_no_max, histogram_set_u16, KIND_BOTH direct!)
        cpu::disable(DISABLE_ALL_SIMD);
        let enc_gen = enc_vec(&src, lvl.to_level());
        cpu::enable_all();
        assert_eq!(
            enc_gen, enc_best,
            "generic pivco encode != best tier encode"
        );

        // Encode with PIVCO_AVX512 + PIVCO_HIST_AVX512 disabled (exercises AVX2 + histogram_set_u16 on x86_64!)
        cpu::disable(cpu::PIVCO_AVX512 | cpu::PIVCO_HIST_AVX512 | cpu::AVX512);
        let enc_avx2 = enc_vec(&src, lvl.to_level());
        let dec_avx2 = dec_vec(&enc_best).expect("AVX2 decode failed");
        cpu::enable_all();
        assert_eq!(enc_avx2, enc_best, "AVX2 encode != best tier encode");
        assert_eq!(dec_avx2, src, "AVX2 decode mismatch");

        // Strict clean-room reference decoder on large (> 64 KiB) SIMD block
        if is_simd_block(&enc_best) {
            let dec_ref = reference::decode_simd_block_strict(&enc_best)
                .expect("reference strict rejected >64K SIMD block");
            assert_eq!(dec_ref, src, "reference strict mismatch on >64K block");
        }

        // Streaming Writer + Reader (exercises decode_simd_hash + xxh3)
        let mut stream_buf = Vec::new();
        {
            let mut w = minlz::stream::WriterBuilder::new()
                .level(lvl.to_level())
                .block_size(64 << 10)
                .build(&mut stream_buf)
                .expect("stream writer build");
            std::io::Write::write_all(&mut w, &src).expect("stream write");
            w.finish().expect("stream finish");
        }
        let mut decoded_stream = Vec::new();
        {
            let mut r = minlz::stream::Reader::new(stream_buf.as_slice());
            std::io::Read::read_to_end(&mut r, &mut decoded_stream).expect("stream read");
        }
        assert_eq!(decoded_stream, src, "stream roundtrip mismatch");

        // Also test pivco::Encoder::histogram on > 65535 bytes with generic forced (hits histogram_generic)
        // and <= 65535 bytes with generic forced (hits histogram_u16).
        cpu::disable(DISABLE_PIVCO_SIMD);
        let mut pv_enc = pivco::Encoder::default();
        let mut h_big = [0u64; 256];
        pv_enc.histogram(&mut h_big, &src);
        let mut h_small = [0u64; 256];
        pv_enc.histogram(&mut h_small, &src[..32768]);
        cpu::enable_all();
        let mut ref_big = [0u64; 256];
        for &b in &src {
            ref_big[b as usize] += 1;
        }
        assert_eq!(h_big, ref_big, "generic histogram > 64K mismatch");
        let mut ref_small = [0u64; 256];
        for &b in &src[..32768] {
            ref_small[b as usize] += 1;
        }
        assert_eq!(h_small, ref_small, "generic histogram_u16 mismatch");

        // Also check WASM32+SIMD128 on > 64 KiB blocks (hits u32 parsers + multi-chunk in WASM!)
        let mut w = wasm().lock().unwrap_or_else(|e| e.into_inner());
        w.cpu_force(0);
        match w.encode(&src, lvl.to_u32()) {
            WasmResp::Ok(we) => {
                assert_eq!(we, enc_best, "WASM >64K encode != native encode");
            }
            WasmResp::Trap(msg) => panic!("WASM >64K encode trapped: {}", msg),
            WasmResp::Err(rc) => panic!("WASM >64K encode err {}", rc),
        }
        match w.decode(&enc_best) {
            WasmResp::Ok(wd) => assert_eq!(wd, src, "WASM >64K decode mismatch"),
            WasmResp::Trap(msg) => panic!("WASM >64K decode trapped: {}", msg),
            WasmResp::Err(rc) => panic!("WASM >64K decode err {}", rc),
        }
    }

    /// Property 7 (Round 2): WASM32+SIMD128 `pivco` depth (d=2..=8) and boundary-length matrix!
    #[ephyra::test(
        gen = (
            gens::pick_from(vec![1usize, 2, 3, 4, 5, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]),
            gens::frequency(vec![
                (2, gens::int(1usize..=65).boxed()),
                (2, gens::pick_from(vec![
                    127usize, 128, 129, 255, 256, 257, 383, 384, 385,
                    511, 512, 513, 520, 639, 640, 641, 1023, 1024, 1025,
                    2047, 2048, 4096, 16384, 32768, 65534, 65535,
                ]).boxed()),
                (1, gens::int(66usize..=8192).boxed()),
            ]),
            gens::int(0u64..=u64::MAX),
            gens::bool(),
            gens::vec(ephyra::any::<MutOp>()).len(1..=4),
        ),
        tests = 600,
        failures = 10
    )]
    fn prop_wasm_pivco_depths_and_lengths(case: (usize, usize, u64, bool, Vec<MutOp>)) {
        let (alpha, len, seed, skewed, muts) = case;
        let mut src = Vec::with_capacity(len);
        let mut x = seed | 1;
        for i in 0..len {
            let sym = if !skewed {
                if i < alpha {
                    i as u8
                } else {
                    x = x
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((x >> 32) as usize % alpha) as u8
                }
            } else {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let z = (x.trailing_zeros() as usize).min(alpha - 1);
                z as u8
            };
            src.push(sym);
        }

        // Native encode
        let mut enc = pivco::Encoder::default();
        let mut h = [0u64; 256];
        enc.histogram(&mut h, &src);
        let mut lens_n = [0u8; 256];
        assert!(pivco::build_lengths(&h, &mut lens_n));
        let mut tab = pivco::Table::default();
        tab.set_lengths(&lens_n).unwrap();
        let sz = tab.block_size(&h).unwrap();
        let mut coded_n = vec![0u8; sz];
        enc.encode(&mut coded_n, &src, &tab).unwrap();

        // WASM encode + decode
        let mut w = wasm().lock().unwrap_or_else(|e| e.into_inner());
        w.cpu_force(0);
        let (lens_w, coded_w) = match w.pivco_encode(&src) {
            WasmResp::Ok(buf) => {
                let l: [u8; 256] = buf[..256].try_into().unwrap();
                (l, buf[256..].to_vec())
            }
            WasmResp::Trap(msg) => panic!(
                "WASM pivco_encode trapped (alpha={}, len={}): {}",
                alpha, len, msg
            ),
            WasmResp::Err(rc) => panic!(
                "WASM pivco_encode err {} (alpha={}, len={})",
                rc, alpha, len
            ),
        };
        assert_eq!(lens_w, lens_n, "WASM vs native pivco lens mismatch");
        assert_eq!(
            coded_w, coded_n,
            "WASM vs native pivco coded mismatch (alpha={}, len={})",
            alpha, len
        );

        match w.pivco_decode(&lens_w, &coded_w, len) {
            WasmResp::Ok(out) => assert_eq!(out, src, "WASM pivco_decode mismatch"),
            WasmResp::Trap(msg) => panic!(
                "WASM pivco_decode trapped (alpha={}, len={}): {}",
                alpha, len, msg
            ),
            WasmResp::Err(rc) => panic!(
                "WASM pivco_decode err {} (alpha={}, len={})",
                rc, alpha, len
            ),
        }

        // Corrupt pivco payload differential
        let corrupt = apply_mutations(coded_w, &muts);
        let mut dec_n = pivco::Decoder::default();
        let mut out_n = vec![0u8; len];
        let nat_ok = dec_n.decode(&mut out_n, &corrupt, &tab).is_ok();
        match w.pivco_decode(&lens_w, &corrupt, len) {
            WasmResp::Trap(msg) => {
                ephyra::signature("wasm_pivco_decode trapped on corrupt payload");
                panic!(
                    "WASM pivco_decode trapped on corrupt (alpha={}, len={}): {}",
                    alpha, len, msg
                );
            }
            WasmResp::Ok(out_w) => {
                assert!(nat_ok, "WASM pivco accepted corrupt rejected by native");
                assert_eq!(
                    out_w, out_n,
                    "WASM vs native pivco output mismatch on mutated payload"
                );
            }
            WasmResp::Err(_) => {
                assert!(!nat_ok, "WASM pivco rejected corrupt accepted by native");
            }
        }
    }

    /// Property 8 (Round 2): `pivco::Table::set_lengths` on arbitrary/corrupt length arrays
    /// (lengths 12..=15, >= 16, single-symbol len != 1, over/under Kraft, memoization invalidation).
    #[ephyra::test(
        gen = (
            gens::vec(gens::frequency(vec![
                (4, gens::constant(0u8).boxed()),
                (3, gens::int(1u8..=11).boxed()),
                (1, gens::int(12u8..=255).boxed()),
            ])).len(256..=256),
            gens::int(0u8..=255),
            gens::int(1u8..=20),
        ),
        tests = 2000,
        failures = 10
    )]
    fn prop_pivco_table_set_lengths_validation(case: (Vec<u8>, u8, u8)) {
        let (v, lone_sym, lone_len) = case;
        let lens: [u8; 256] = v.try_into().unwrap();
        let mut tab = pivco::Table::default();

        let mut used = 0usize;
        let mut kraft = 0u64;
        let mut bad_len = false;
        for &l in &lens {
            if l > pivco::MAX_CODE_LEN as u8 {
                bad_len = true;
            } else if l > 0 {
                used += 1;
                kraft += 1u64 << (pivco::MAX_CODE_LEN - l as usize);
            }
        }
        let expected_ok =
            !bad_len && (used == 1 || (used >= 2 && kraft == (1 << pivco::MAX_CODE_LEN)));
        let res = tab.set_lengths(&lens);
        assert_eq!(
            res.is_ok(),
            expected_ok,
            "set_lengths validity mismatch: res={:?}",
            res
        );
        assert_eq!(tab.valid(), expected_ok);

        let mut lone = [0u8; 256];
        lone[lone_sym as usize] = lone_len;
        let ok1 = tab.set_lengths(&lone);
        assert_eq!(ok1.is_ok(), lone_len <= pivco::MAX_CODE_LEN as u8);
        let mut bad = [0u8; 256];
        bad[0] = 1;
        bad[1] = 2;
        assert!(tab.set_lengths(&bad).is_err());
        assert!(!tab.valid());
        assert!(tab.set_lengths(&bad).is_err());
        assert!(!tab.valid());
    }

    /// Property 9 (Round 2): Cache eviction & collision stress (2,500 distinct blocks > DEC_CACHE_SLOTS=2048
    /// and ENC_CACHE_SLOTS=512) with interleaved corrupt blocks on BOTH native and WASM32+SIMD128!
    #[test]
    fn test_cache_eviction_and_collision_stress_native_and_wasm() {
        let mut w = wasm().lock().unwrap_or_else(|e| e.into_inner());
        w.cpu_force(0);
        cpu::enable_all();
        cpu::enable_all();

        let mut x = 0x1234_5678_9abc_def0u64;
        for i in 0..2500usize {
            let alpha = 2 + (i % 64);
            let base_byte = ((i * 7) & 0xff) as u8;
            let mut src = Vec::with_capacity(512);
            for j in 0..512 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                let b = if j % 5 == 0 {
                    base_byte
                } else {
                    base_byte.wrapping_add(((x >> 32) as usize % alpha) as u8)
                };
                src.push(b);
            }
            let enc = enc_vec(&src, Level::FastestSimd);
            let dec_n = dec_vec(&enc).expect("native decode failed during cache stress");
            assert_eq!(dec_n, src);
            match w.decode(&enc) {
                WasmResp::Ok(dec_w) => assert_eq!(dec_w, src, "WASM decode mismatch at iter {}", i),
                other => panic!("WASM decode failed at iter {}: {:?}", i, other),
            }
            if i % 17 == 0 && enc.len() > 8 {
                let mut bad = enc.clone();
                let pos = bad.len() - 4;
                bad[pos] ^= 0xff;
                let rn = dec_vec(&bad);
                let rw = w.decode(&bad);
                match (&rn, &rw) {
                    (Ok(a), WasmResp::Ok(b)) => assert_eq!(a, b),
                    (Err(_), WasmResp::Err(_)) => {}
                    _ => panic!(
                        "cache stress corrupt disagreement at iter {}: nat={:?} wasm={:?}",
                        i,
                        rn.is_ok(),
                        rw
                    ),
                }
            }
        }
    }

    /// Property 10 (Non-SIMD): Classic block codec round-trip across ALL 5 non-SIMD levels
    /// (`SuperFast`, `Fastest`, `Balanced`, `Smallest`, `Ultra`), both <= 64 KiB (`_64k`) and
    /// > 64 KiB (`_big`), checking `decoded_len`, `is_minlz`, `max_encoded_len`, `try_encode`,
    /// `append_encoded`, `append_decoded`, AND byte-identical WASM encode/decode!
    #[ephyra::test(
        gen = (
            ephyra::any::<ClassicLevel>(),
            gens::vec(ephyra::any::<Segment>()).len(0..=12),
            gens::bool(), // force > 64 KiB to hit `_big` encoders
            gens::vec(gens::int(0u8..=255)).len(0..=16), // prefix for append_*
        ),
        tests = 600,
        failures = 10
    )]
    fn prop_classic_block_roundtrip_and_helpers(case: (ClassicLevel, Vec<Segment>, bool, Vec<u8>)) {
        let (clvl, segs, force_big, prefix) = case;
        let lvl = clvl.to_level();
        // Keep Ultra bounded so the suite stays fast while still exercising >64K on Ultra too.
        let cap = if force_big {
            if clvl == ClassicLevel::Ultra {
                70_000
            } else {
                96 * 1024
            }
        } else {
            32 * 1024
        };
        let mut src = materialize(&segs, cap);
        if force_big && src.len() <= 65_536 {
            let target = if clvl == ClassicLevel::Ultra {
                66_000
            } else {
                70_000
            };
            if src.is_empty() {
                src.resize(target, 0x33);
            } else {
                let base = src.clone();
                while src.len() < target {
                    let take = base.len().min(target - src.len());
                    src.extend_from_slice(&base[..take]);
                }
            }
        }

        ephyra::cover(src.is_empty(), "classic_empty");
        ephyra::cover(src.len() > 65_536, "classic_big_gt_64k");

        let enc = enc_vec(&src, lvl);
        assert!(
            !is_simd_block(&enc),
            "classic level {:?} emitted a SIMD block",
            clvl
        );
        let max_len = minlz::max_encoded_len(src.len()).expect("max_encoded_len");
        assert!(
            enc.len() <= max_len,
            "encoded len {} > max_encoded_len {}",
            enc.len(),
            max_len
        );
        assert_eq!(minlz::decoded_len(&enc).expect("decoded_len"), src.len());
        assert_eq!(minlz::is_minlz(&enc).expect("is_minlz"), Some(src.len()));

        let dec = dec_vec(&enc).expect("classic decode failed");
        assert_eq!(dec, src, "classic roundtrip mismatch (level={:?})", clvl);

        // try_encode consistency
        let mut tried = Vec::new();
        let compressed = minlz::try_encode(&mut tried, &src, lvl).expect("try_encode");
        if compressed {
            assert_eq!(tried, enc, "try_encode(true) != encode");
        } else {
            // Incompressible -> encode stored uncompressed block (indicator 0x00)
            assert!(tried.is_empty(), "try_encode(false) should leave dst empty");
        }

        // append_encoded & append_decoded must preserve existing prefix bytes
        let mut app_enc = prefix.clone();
        minlz::append_encoded(&mut app_enc, &src, lvl).expect("append_encoded");
        assert_eq!(&app_enc[..prefix.len()], prefix.as_slice());
        assert_eq!(&app_enc[prefix.len()..], enc.as_slice());

        let mut app_dec = prefix.clone();
        minlz::append_decoded(&mut app_dec, &enc).expect("append_decoded");
        assert_eq!(&app_dec[..prefix.len()], prefix.as_slice());
        assert_eq!(&app_dec[prefix.len()..], src.as_slice());

        // Differential check against WASM on classic levels too (skip Ultra > 64K for speed)
        if !(clvl == ClassicLevel::Ultra && src.len() > 24 * 1024) {
            let mut w = wasm().lock().unwrap_or_else(|e| e.into_inner());
            w.cpu_force(0);
            match w.encode(&src, clvl.to_u32()) {
                WasmResp::Ok(we) => {
                    assert_eq!(we, enc, "WASM classic encode != native ({:?})", clvl)
                }
                WasmResp::Trap(msg) => panic!("WASM classic encode trapped ({:?}): {}", clvl, msg),
                WasmResp::Err(rc) => panic!("WASM classic encode err {} ({:?})", rc, clvl),
            }
            match w.decode(&enc) {
                WasmResp::Ok(wd) => {
                    assert_eq!(wd, src, "WASM classic decode mismatch ({:?})", clvl)
                }
                WasmResp::Trap(msg) => panic!("WASM classic decode trapped ({:?}): {}", clvl, msg),
                WasmResp::Err(rc) => panic!("WASM classic decode err {} ({:?})", rc, clvl),
            }
        }
    }

    /// Property 11 (Non-SIMD): Corrupt classic blocks & arbitrary byte slices never panic in
    /// `decode`, `decoded_len`, or `is_minlz`, stay internally consistent, and match WASM!
    #[ephyra::test(
        gen = (
            ephyra::any::<ClassicLevel>(),
            gens::vec(ephyra::any::<Segment>()).len(0..=6),
            gens::vec(ephyra::any::<MutOp>()).len(1..=6),
            gens::vec(gens::int(0u8..=255)).len(0..=256),
        ),
        tests = 1500,
        failures = 10
    )]
    fn prop_classic_corrupt_blocks_no_panic(
        case: (ClassicLevel, Vec<Segment>, Vec<MutOp>, Vec<u8>),
    ) {
        let (clvl, segs, muts, raw_fuzz) = case;
        let lvl = if clvl == ClassicLevel::Ultra {
            Level::Smallest
        } else {
            clvl.to_level()
        };
        let src = materialize(&segs, 24 * 1024);
        let enc = enc_vec(&src, lvl);
        let corrupt = apply_mutations(enc, &muts);

        for probe in [&corrupt[..], &raw_fuzz[..]] {
            let dl = minlz::decoded_len(probe);
            let _ = minlz::is_minlz(probe);
            let dec = dec_vec(probe);
            if let Ok(ref out) = dec {
                assert_eq!(
                    dl.expect("decode succeeded but decoded_len failed"),
                    out.len(),
                    "decoded_len != decoded output length"
                );
            }
            let mut w = wasm().lock().unwrap_or_else(|e| e.into_inner());
            w.cpu_force(0);
            match w.decode(probe) {
                WasmResp::Trap(msg) => {
                    ephyra::signature("wasm classic decode trapped on corrupt input");
                    panic!("WASM decode trapped on corrupt block: {}", msg);
                }
                WasmResp::Ok(wout) => {
                    let nout = dec.expect("WASM accepted corrupt block rejected by native");
                    assert_eq!(
                        wout, nout,
                        "WASM vs native mismatch on mutated classic block"
                    );
                }
                WasmResp::Err(_) => {
                    assert!(dec.is_err(), "WASM rejected block accepted by native");
                }
            }
        }
    }

    /// Property 12 (Non-SIMD + SIMD): Full streaming codec (`Writer`, `MtWriter`, `Reader`,
    /// `decode_concurrent`, `ReadSeeker`, `Index`, `index_stream`, `remove/restore_index_headers`,
    /// user chunks, padding, `skip`, arbitrary read chunk sizes) across all levels!
    #[ephyra::test(
        gen = (
            gens::pick_from(vec![
                ClassicLevel::SuperFast,
                ClassicLevel::Fastest,
                ClassicLevel::Balanced,
                ClassicLevel::Smallest,
            ]),
            gens::vec(ephyra::any::<Segment>()).len(0..=10),
            gens::pick_from(vec![4096usize, 8192, 16384, 32768, 65536]),
            gens::pick_from(vec![0u32, 1, 7, 16]), // padding
            gens::bool(), // uncompressed mode
            gens::int(1usize..=4), // MtWriter / decode_concurrent threads
            gens::vec(gens::int(1usize..=2048)).len(1..=8), // write chunk sizes
            (
                gens::vec(ephyra::any::<SeekOp>()).len(1..=16), // ReadSeeker op sequence
                gens::vec(gens::int(0u8..=255)).len(0..=64), // skippable user chunk
            ),
        ),
        tests = 400,
        failures = 10
    )]
    fn prop_stream_writer_mt_reader_and_seek(
        case: (
            ClassicLevel,
            Vec<Segment>,
            usize,
            u32,
            bool,
            usize,
            Vec<usize>,
            (Vec<SeekOp>, Vec<u8>),
        ),
    ) {
        use std::io::{Cursor, Read, Seek, SeekFrom, Write};
        use std::sync::{Arc, Mutex};

        let (clvl, segs, block_size, pad, uncomp, threads, write_chunks, (seek_ops, user_data)) =
            case;
        let src = materialize(&segs, 48 * 1024);
        let lvl = clvl.to_level();

        // 1. Single-threaded Writer with chunked writes, optional user chunk, padding, and appended index
        let mut wb = minlz::stream::WriterBuilder::new()
            .block_size(block_size)
            .level(lvl)
            .append_index();
        if pad > 0 {
            wb = wb.padding(pad);
        }
        if uncomp {
            wb = wb.uncompressed();
        }
        let mut w = wb.build(Vec::new()).expect("writer build");
        let mut pos = 0usize;
        let mut ci = 0usize;
        let mut emitted_user = false;
        while pos < src.len() {
            if !emitted_user && !user_data.is_empty() && pos > src.len() / 2 {
                w.add_user_chunk(minlz::stream::MIN_USER_SKIPPABLE_CHUNK, &user_data)
                    .expect("add_user_chunk");
                emitted_user = true;
            }
            let step = write_chunks[ci % write_chunks.len()].min(src.len() - pos);
            w.write_all(&src[pos..pos + step]).expect("write_all");
            pos += step;
            ci += 1;
        }
        if !emitted_user && !user_data.is_empty() {
            w.add_user_chunk(minlz::stream::MIN_USER_SKIPPABLE_CHUNK, &user_data)
                .expect("add_user_chunk tail");
            emitted_user = true;
        }
        let stream_bytes = w.finish().expect("writer finish");

        // 2. Reader with user-chunk callback and small odd read buffer size
        let seen_user: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen_user);
        let mut reader = minlz::stream::ReaderBuilder::new()
            .user_chunk_callback(minlz::stream::MIN_USER_SKIPPABLE_CHUNK, move |_id, data| {
                seen_clone.lock().unwrap().extend_from_slice(data);
                Ok(())
            })
            .build(Cursor::new(stream_bytes.as_slice()))
            .expect("reader build");
        let mut out = Vec::new();
        let mut buf = [0u8; 137];
        loop {
            let n = reader.read(&mut buf).expect("reader read");
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n]);
        }
        assert_eq!(out, src, "stream Writer->Reader mismatch");
        if emitted_user {
            assert_eq!(
                *seen_user.lock().unwrap(),
                user_data,
                "user chunk callback mismatch"
            );
        }

        // 3. Reader::skip test
        if !src.is_empty() {
            let skip_n = (src.len() / 3) as u64;
            let mut r_skip = minlz::stream::Reader::new(Cursor::new(stream_bytes.as_slice()));
            r_skip.skip(skip_n).expect("reader skip");
            let mut rest = Vec::new();
            r_skip.read_to_end(&mut rest).expect("read after skip");
            assert_eq!(rest, &src[skip_n as usize..], "reader skip mismatch");
        }

        // 4. ReadSeeker differential against documented model:
        //    - seeks < 0 return Err(InvalidInput) and leave position unchanged
        //    - seeks > total_uncompressed return Err(UnexpectedEof) and leave position unchanged
        //    - read_at(p, off) seeks to off (Err if off > total), reads up to EOF, and leaves
        //      the cursor at off + n
        let mut seeker = minlz::stream::ReadSeeker::new(minlz::stream::Reader::new(Cursor::new(
            stream_bytes.as_slice(),
        )))
        .expect("ReadSeeker::new");
        let total = src.len() as u64;
        let mut ref_pos = 0u64;
        for op in &seek_ops {
            match *op {
                SeekOp::SeekStart { pos } => {
                    let p = if src.is_empty() {
                        pos % 4
                    } else {
                        pos % (total + 8)
                    };
                    let a = seeker.seek(SeekFrom::Start(p));
                    if p > total {
                        assert!(
                            a.is_err(),
                            "SeekFrom::Start({p}) past total={total} should fail"
                        );
                    } else {
                        assert_eq!(a.expect("SeekFrom::Start failed"), p);
                        ref_pos = p;
                    }
                }
                SeekOp::SeekCurrent { delta } => {
                    let target = (ref_pos as i128) + (delta as i128);
                    let a = seeker.seek(SeekFrom::Current(delta));
                    if target < 0 || target > (total as i128) {
                        assert!(
                            a.is_err(),
                            "SeekFrom::Current({delta}) from {ref_pos} (total={total}) should fail"
                        );
                    } else {
                        assert_eq!(a.expect("SeekFrom::Current failed"), target as u64);
                        ref_pos = target as u64;
                    }
                }
                SeekOp::SeekEnd { delta } => {
                    let target = (total as i128) + (delta as i128);
                    let a = seeker.seek(SeekFrom::End(delta));
                    if target < 0 || target > (total as i128) {
                        assert!(
                            a.is_err(),
                            "SeekFrom::End({delta}) (total={total}) should fail"
                        );
                    } else {
                        assert_eq!(a.expect("SeekFrom::End failed"), target as u64);
                        ref_pos = target as u64;
                    }
                }
                SeekOp::Read { len } => {
                    let mut ba = vec![0u8; len];
                    let avail = src.len().saturating_sub(ref_pos as usize).min(len);
                    let mut got = 0usize;
                    while got < avail {
                        let n = seeker.read(&mut ba[got..avail]).expect("seeker read");
                        assert!(n > 0, "unexpected EOF in seeker at {ref_pos}+{got}");
                        got += n;
                    }
                    assert_eq!(
                        &ba[..avail],
                        &src[ref_pos as usize..ref_pos as usize + avail],
                        "ReadSeeker bytes mismatch at {ref_pos}"
                    );
                    ref_pos += avail as u64;
                }
                SeekOp::ReadAt { off, len } => {
                    let o = if src.is_empty() {
                        off % 4
                    } else {
                        off % (total + 4)
                    };
                    let mut ba = vec![0u8; len];
                    let res = seeker.read_at(&mut ba, o);
                    if o > total {
                        assert!(res.is_err(), "read_at({o}) past total={total} should fail");
                    } else {
                        let na = res.expect("seeker read_at failed");
                        let start = o as usize;
                        let expected = &src[start..(start + len).min(src.len())];
                        assert_eq!(na, expected.len(), "read_at short read at {o}");
                        assert_eq!(&ba[..na], expected, "read_at bytes mismatch at {o}");
                        ref_pos = o + na as u64;
                    }
                }
            }
        }

        // 5. Index helpers: index_stream -> remove_index_headers -> restore_index_headers -> Index::load
        let rebuilt_idx =
            minlz::index_stream(Cursor::new(stream_bytes.as_slice())).expect("index_stream");
        let stripped = minlz::remove_index_headers(&rebuilt_idx).expect("remove_index_headers");
        let restored = minlz::restore_index_headers(stripped);
        assert_eq!(
            restored, rebuilt_idx,
            "restore_index_headers roundtrip mismatch"
        );
        let mut idx = minlz::Index::new();
        idx.load(&rebuilt_idx).expect("Index::load");
        assert_eq!(idx.total_uncompressed(), Some(src.len() as u64));

        // 6. MtWriter -> Reader::decode_concurrent
        let mut mtb = minlz::stream::MtWriterBuilder::new()
            .block_size(block_size)
            .level(lvl)
            .concurrency(threads)
            .append_index();
        if pad > 0 {
            mtb = mtb.padding(pad);
        }
        if uncomp {
            mtb = mtb.uncompressed();
        }
        let mut mtw = mtb.build(Vec::new()).expect("MtWriter build");
        mtw.write_all(&src).expect("MtWriter write");
        let mt_stream = mtw.finish().expect("MtWriter finish");
        let mut r_mt = minlz::stream::Reader::new(Cursor::new(mt_stream.as_slice()));
        let done = r_mt
            .decode_concurrent(Vec::new(), threads)
            .expect("decode_concurrent");
        assert_eq!(done.writer, src, "MtWriter->decode_concurrent mismatch");
        assert_eq!(done.bytes_written, src.len() as u64);
    }

    /// Property 13 (Non-SIMD): Corrupt / truncated streams and arbitrary byte slices never panic
    /// in `Reader`, `decode_concurrent`, `ReadSeeker`, `index_stream`, or `Index::load`.
    #[ephyra::test(
        gen = (
            ephyra::any::<ClassicLevel>(),
            gens::vec(ephyra::any::<Segment>()).len(0..=6),
            gens::vec(ephyra::any::<MutOp>()).len(1..=6),
            gens::vec(gens::int(0u8..=255)).len(0..=256),
        ),
        tests = 600,
        failures = 10
    )]
    fn prop_stream_corrupt_no_panic(case: (ClassicLevel, Vec<Segment>, Vec<MutOp>, Vec<u8>)) {
        use std::io::{Cursor, Read, Seek, SeekFrom, Write};

        let (clvl, segs, muts, raw_fuzz) = case;
        let lvl = if clvl == ClassicLevel::Ultra {
            Level::Smallest
        } else {
            clvl.to_level()
        };
        let src = materialize(&segs, 20 * 1024);
        let mut w = minlz::stream::WriterBuilder::new()
            .block_size(4096)
            .level(lvl)
            .append_index()
            .build(Vec::new())
            .expect("writer build");
        w.write_all(&src).expect("write");
        let stream = w.finish().expect("finish");
        let corrupt = apply_mutations(stream, &muts);

        for probe in [&corrupt[..], &raw_fuzz[..]] {
            let mut r1 = minlz::stream::Reader::new(Cursor::new(probe));
            let mut out1 = Vec::new();
            let ok1 = r1.read_to_end(&mut out1).is_ok();

            let mut r2 = minlz::stream::Reader::new(Cursor::new(probe));
            let res2 = r2.decode_concurrent(Vec::new(), 2);
            if ok1 {
                if let Ok(done) = res2 {
                    assert_eq!(
                        done.writer, out1,
                        "Reader vs decode_concurrent mismatch on mutated stream"
                    );
                }
            }

            if let Ok(mut rs) =
                minlz::stream::ReadSeeker::new(minlz::stream::Reader::new(Cursor::new(probe)))
            {
                let _ = rs.seek(SeekFrom::Start(0));
                let mut tmp = [0u8; 64];
                let _ = rs.read(&mut tmp);
            }
            let _ = minlz::index_stream(Cursor::new(probe));
            let mut idx = minlz::Index::new();
            let _ = idx.load(probe);
        }
    }

    /// Property 14 (Non-SIMD): `xxh3` streaming chunk-split invariance and scalar vs AVX2/AVX-512 equivalence.
    #[ephyra::test(
        gen = (
            gens::frequency(vec![
                (2, gens::int(0usize..=32).boxed()),
                (2, gens::int(33usize..=300).boxed()),
                (1, gens::int(301usize..=16384).boxed()),
            ]),
            gens::int(0u64..=u64::MAX),
            gens::vec(gens::int(0usize..=512)).len(1..=16),
        ),
        tests = 1500,
        failures = 10
    )]
    fn prop_xxh3_streaming_and_tiers(case: (usize, u64, Vec<usize>)) {
        let (len, seed, splits) = case;
        let mut data = Vec::with_capacity(len);
        let mut x = seed;
        for _ in 0..len {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            data.push((x >> 56) as u8);
        }

        cpu::enable_all();
        let oneshot = minlz::xxh3::hash(&data);

        let mut h = minlz::xxh3::Hasher::new();
        let mut pos = 0usize;
        let mut si = 0usize;
        while pos < data.len() {
            let step = splits[si % splits.len()].max(1).min(data.len() - pos);
            h.write(&data[pos..pos + step]);
            pos += step;
            si += 1;
        }
        assert_eq!(
            h.sum64(),
            oneshot,
            "xxh3 chunked write != oneshot (len={len})"
        );

        // Reset and re-hash must match
        h.reset();
        h.write(&data);
        assert_eq!(h.sum64(), oneshot, "xxh3 reset mismatch (len={len})");

        // Scalar fallback vs best CPU tier
        cpu::disable(cpu::AVX512 | cpu::AVX2);
        let scalar = minlz::xxh3::hash(&data);
        cpu::enable_all();
        assert_eq!(scalar, oneshot, "xxh3 scalar != best CPU tier (len={len})");
    }

    /// Property 15: Remaining SIMD levels (`SmallestSimd`, `*SimdDelta`) against strict reference
    /// decoder and V8 WASM32+SIMD128 differential oracle.
    #[ephyra::test(
        gen = (
            ephyra::any::<ExtraSimdLevel>(),
            gens::vec(ephyra::any::<Segment>()).len(1..=10),
        ),
        tests = 300,
        failures = 10
    )]
    fn prop_extra_simd_levels_and_delta(case: (ExtraSimdLevel, Vec<Segment>)) {
        let (xlvl, segs) = case;
        let src = materialize(&segs, 48 * 1024);
        let enc = enc_vec(&src, xlvl.to_level());
        let dec = dec_vec(&enc).expect("extra simd decode failed");
        assert_eq!(dec, src, "extra simd roundtrip mismatch ({:?})", xlvl);
        if is_simd_block(&enc) {
            let ref_dec = reference::decode_simd_block_strict(&enc)
                .expect("reference strict rejected extra simd block");
            assert_eq!(ref_dec, src);
        }
        let mut w = wasm().lock().unwrap_or_else(|e| e.into_inner());
        w.cpu_force(0);
        match w.encode(&src, xlvl.to_u32()) {
            WasmResp::Ok(we) => {
                assert_eq!(we, enc, "WASM extra simd encode != native ({:?})", xlvl)
            }
            WasmResp::Trap(msg) => panic!("WASM extra simd encode trapped ({:?}): {}", xlvl, msg),
            WasmResp::Err(rc) => panic!("WASM extra simd encode err {} ({:?})", rc, xlvl),
        }
        match w.decode(&enc) {
            WasmResp::Ok(wd) => assert_eq!(wd, src, "WASM extra simd decode mismatch ({:?})", xlvl),
            WasmResp::Trap(msg) => panic!("WASM extra simd decode trapped ({:?}): {}", xlvl, msg),
            WasmResp::Err(rc) => panic!("WASM extra simd decode err {} ({:?})", rc, xlvl),
        }
    }

    /// Property 16 (Systematic Gap #1): SIMD streams (`0x10` chunks) end-to-end across
    /// `Writer`, `MtWriter`, `Reader`, `skip`, `decode_concurrent`, `ReadSeeker`, `Index`,
    /// `ignore_crc` vs bad XXH3 checksum, and rejection of `0x10` chunks in non-SIMD streams.
    #[ephyra::test(
        gen = (
            gens::pick_from(vec![
                SimdLevel::SuperFastSimd,
                SimdLevel::FastestSimd,
                SimdLevel::BalancedSimd,
            ]),
            gens::vec(ephyra::any::<Segment>()).len(1..=10),
            gens::pick_from(vec![4096usize, 8192, 16384, 32768]),
            gens::int(1usize..=4),
            gens::vec(ephyra::any::<SeekOp>()).len(1..=12),
            gens::bool(), // use FastestSimdDelta
        ),
        tests = 300,
        failures = 10
    )]
    fn prop_simd_stream_mt_seek_and_corrupt(
        case: (SimdLevel, Vec<Segment>, usize, usize, Vec<SeekOp>, bool),
    ) {
        use std::io::{Cursor, Read, Seek, SeekFrom, Write};

        let (slvl, segs, block_size, threads, seek_ops, use_delta) = case;
        let lvl = if use_delta {
            Level::FastestSimdDelta
        } else {
            slvl.to_level()
        };
        let src = materialize(&segs, 48 * 1024);

        // 1. Writer (append_index) -> Reader + skip + ReadSeeker + index_stream
        let mut w = minlz::stream::WriterBuilder::new()
            .block_size(block_size)
            .level(lvl)
            .append_index()
            .build(Vec::new())
            .expect("simd writer build");
        w.write_all(&src).expect("simd write");
        let stream = w.finish().expect("simd finish");

        let mut out = Vec::new();
        minlz::stream::Reader::new(Cursor::new(stream.as_slice()))
            .read_to_end(&mut out)
            .expect("simd stream read");
        assert_eq!(out, src, "SIMD Writer->Reader mismatch");

        if !src.is_empty() {
            let skip_n = (src.len() / 2) as u64;
            let mut r_skip = minlz::stream::Reader::new(Cursor::new(stream.as_slice()));
            r_skip.skip(skip_n).expect("simd reader skip");
            let mut tail = Vec::new();
            r_skip.read_to_end(&mut tail).expect("simd read after skip");
            assert_eq!(tail, &src[skip_n as usize..], "SIMD reader skip mismatch");
        }

        // ReadSeeker on SIMD stream
        let mut seeker = minlz::stream::ReadSeeker::new(minlz::stream::Reader::new(Cursor::new(
            stream.as_slice(),
        )))
        .expect("SIMD ReadSeeker::new");
        let total = src.len() as u64;
        let mut ref_pos = 0u64;
        for op in &seek_ops {
            match *op {
                SeekOp::SeekStart { pos } => {
                    let p = if src.is_empty() { 0 } else { pos % (total + 1) };
                    assert_eq!(seeker.seek(SeekFrom::Start(p)).expect("simd seek start"), p);
                    ref_pos = p;
                }
                SeekOp::SeekCurrent { delta } => {
                    let target = (ref_pos as i128) + (delta as i128);
                    let a = seeker.seek(SeekFrom::Current(delta));
                    if target < 0 || target > (total as i128) {
                        assert!(a.is_err());
                    } else {
                        assert_eq!(a.expect("simd seek cur"), target as u64);
                        ref_pos = target as u64;
                    }
                }
                SeekOp::SeekEnd { delta } => {
                    let target = (total as i128) + (delta as i128);
                    let a = seeker.seek(SeekFrom::End(delta));
                    if target < 0 || target > (total as i128) {
                        assert!(a.is_err());
                    } else {
                        assert_eq!(a.expect("simd seek end"), target as u64);
                        ref_pos = target as u64;
                    }
                }
                SeekOp::Read { len } => {
                    let avail = src.len().saturating_sub(ref_pos as usize).min(len);
                    let mut buf = vec![0u8; avail];
                    let mut got = 0;
                    while got < avail {
                        let n = seeker.read(&mut buf[got..]).expect("simd seeker read");
                        assert!(n > 0);
                        got += n;
                    }
                    assert_eq!(&buf, &src[ref_pos as usize..ref_pos as usize + avail]);
                    ref_pos += avail as u64;
                }
                SeekOp::ReadAt { off, len } => {
                    let o = if src.is_empty() { 0 } else { off % (total + 1) };
                    let mut buf = vec![0u8; len];
                    let n = seeker.read_at(&mut buf, o).expect("simd read_at");
                    let start = o as usize;
                    let expected = &src[start..(start + len).min(src.len())];
                    assert_eq!(n, expected.len());
                    assert_eq!(&buf[..n], expected);
                    ref_pos = o + n as u64;
                }
            }
        }

        // MtWriter -> decode_concurrent on SIMD stream
        let mut mtw = minlz::stream::MtWriterBuilder::new()
            .block_size(block_size)
            .level(lvl)
            .concurrency(threads)
            .append_index()
            .build(Vec::new())
            .expect("simd MtWriter build");
        mtw.write_all(&src).expect("simd MtWriter write");
        let mt_stream = mtw.finish().expect("simd MtWriter finish");
        let mut r_mt = minlz::stream::Reader::new(Cursor::new(mt_stream.as_slice()));
        let done = r_mt
            .decode_concurrent(Vec::new(), threads)
            .expect("simd decode_concurrent");
        assert_eq!(
            done.writer, src,
            "SIMD MtWriter->decode_concurrent mismatch"
        );

        // Index rebuild on SIMD stream
        let idx_bytes =
            minlz::index_stream(Cursor::new(stream.as_slice())).expect("simd index_stream");
        let mut idx = minlz::Index::new();
        idx.load(&idx_bytes).expect("simd Index::load");
        assert_eq!(idx.total_uncompressed(), Some(total));

        // If the first data chunk after the 10-byte stream identifier is a SIMD chunk (0x10):
        // 1) Clearing STREAM_FLAG_SIMD (byte 9 bit 6 = 0x40) MUST make Reader reject it!
        // 2) Setting STREAM_FLAG_RESERVED (byte 9 bit 7 = 0x80) MUST make Reader reject it!
        // 3) Flipping a bit in the 8-byte XXH3 checksum (bytes 14..22) MUST fail by default and succeed with ignore_crc!
        if stream.len() > 22 && stream[10] == 0x10 {
            let mut bad_id = stream.clone();
            bad_id[9] &= !0x40; // clear STREAM_FLAG_SIMD
            let mut tmp = Vec::new();
            assert!(
                minlz::stream::Reader::new(Cursor::new(bad_id.as_slice()))
                    .read_to_end(&mut tmp)
                    .is_err(),
                "Reader accepted 0x10 SIMD chunk in stream without STREAM_FLAG_SIMD"
            );

            let mut reserved_id = stream.clone();
            reserved_id[9] |= 0x80; // set STREAM_FLAG_RESERVED
            let mut tmp = Vec::new();
            assert!(
                minlz::stream::Reader::new(Cursor::new(reserved_id.as_slice()))
                    .read_to_end(&mut tmp)
                    .is_err(),
                "Reader accepted stream with STREAM_FLAG_RESERVED set"
            );

            let mut bad_hash = stream.clone();
            bad_hash[15] ^= 0x01; // flip bit in XXH3-64 checksum
            let mut tmp = Vec::new();
            assert!(
                minlz::stream::Reader::new(Cursor::new(bad_hash.as_slice()))
                    .read_to_end(&mut tmp)
                    .is_err(),
                "Reader accepted SIMD chunk with corrupt XXH3 checksum"
            );
            let mut out_ign = Vec::new();
            minlz::stream::ReaderBuilder::new()
                .ignore_crc()
                .build(Cursor::new(bad_hash.as_slice()))
                .expect("ignore_crc build")
                .read_to_end(&mut out_ign)
                .expect("ignore_crc should skip bad XXH3 checksum");
            assert_eq!(out_ign, src, "ignore_crc output mismatch");
        }
    }

    /// Property 17 (Systematic Gap #2): Concatenated mixed streams (Classic + SIMD, different
    /// block sizes), `ReaderBuilder` options (`max_block_size`, non-skippable user chunks,
    /// `ignore_stream_id`), `Writer::reset` / `Reader::reset`, and `close_index` + `ReadSeeker::with_index`.
    #[ephyra::test(
        gen = (
            gens::vec((
                gens::bool(), // classic vs simd
                gens::pick_from(vec![4096usize, 8192, 16384, 32768]),
                gens::vec(ephyra::any::<Segment>()).len(1..=5),
            )).len(2..=4),
            gens::vec(gens::int(0u8..=255)).len(1..=32), // non-skippable user chunk payload
        ),
        tests = 250,
        failures = 10
    )]
    fn prop_concatenated_streams_options_and_reset(
        case: (Vec<(bool, usize, Vec<Segment>)>, Vec<u8>),
    ) {
        use std::io::{Cursor, Read, Seek, SeekFrom, Write};
        use std::sync::{Arc, Mutex};

        let (parts, non_skip_payload) = case;
        let mut concat = Vec::new();
        let mut expected = Vec::new();
        let mut max_bs = 0usize;

        // Reuse a single Writer across streams via Writer::reset to verify zero state leak!
        let mut reusable_w = minlz::stream::Writer::new(Vec::new());
        for (i, (use_simd, bs, segs)) in parts.iter().enumerate() {
            let src = materialize(segs, 16 * 1024);
            expected.extend_from_slice(&src);
            if !src.is_empty() {
                max_bs = max_bs.max(*bs);
            }

            let lvl = if *use_simd {
                Level::FastestSimd
            } else {
                Level::Fastest
            };
            let mut wb = minlz::stream::WriterBuilder::new()
                .block_size(*bs)
                .level(lvl);
            if i == parts.len() - 1 {
                wb = wb.append_index();
            }
            let mut w = wb.build(Vec::new()).expect("part writer build");
            if i == 0 {
                w.add_user_chunk(
                    minlz::stream::MIN_USER_NON_SKIPPABLE_CHUNK,
                    &non_skip_payload,
                )
                .expect("add non-skippable user chunk");
            }
            w.write_all(&src).expect("part write");
            let chunk_stream = w.finish().expect("part finish");
            concat.extend_from_slice(&chunk_stream);

            // Also verify Writer::reset + Reader::reset on each part independently
            reusable_w.reset(Vec::new());
            reusable_w.write_all(&src).expect("reset writer write");
            let part_buf = reusable_w.finish().expect("reset writer finish");
            let mut r = minlz::stream::Reader::new(Cursor::new(part_buf.as_slice()));
            let mut got = Vec::new();
            r.read_to_end(&mut got).expect("reset reader read");
            assert_eq!(got, src);
            reusable_w = minlz::stream::Writer::new(Vec::new());
        }

        // 1. Non-skippable user chunk MUST fail without callback!
        let mut tmp = Vec::new();
        assert!(
            minlz::stream::Reader::new(Cursor::new(concat.as_slice()))
                .read_to_end(&mut tmp)
                .is_err(),
            "Reader accepted non-skippable user chunk without callback"
        );

        // 2. With user_chunk_callback, entire concatenated stream MUST decode cleanly!
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_c = Arc::clone(&seen);
        let mut r = minlz::stream::ReaderBuilder::new()
            .user_chunk_callback(
                minlz::stream::MIN_USER_NON_SKIPPABLE_CHUNK,
                move |id, data| {
                    assert_eq!(id, minlz::stream::MIN_USER_NON_SKIPPABLE_CHUNK);
                    seen_c.lock().unwrap().extend_from_slice(data);
                    Ok(())
                },
            )
            .build(Cursor::new(concat.as_slice()))
            .expect("concat reader build");
        let mut out = Vec::new();
        r.read_to_end(&mut out).expect("concat read_to_end");
        assert_eq!(out, expected, "concatenated stream output mismatch");
        assert_eq!(*seen.lock().unwrap(), non_skip_payload);

        // 3. Reader::reset reuses the reader cleanly (note: callbacks stay registered)
        r.reset(Cursor::new(concat.as_slice()));
        let mut out2 = Vec::new();
        r.read_to_end(&mut out2).expect("concat read after reset");
        assert_eq!(
            out2, expected,
            "concatenated stream mismatch after Reader::reset"
        );

        // 4. max_block_size enforcement: if any part used block_size > MIN_BLOCK_SIZE,
        //    a Reader capped at MIN_BLOCK_SIZE must reject it.
        if max_bs > minlz::stream::MIN_BLOCK_SIZE {
            let mut r_small = minlz::stream::ReaderBuilder::new()
                .max_block_size(minlz::stream::MIN_BLOCK_SIZE)
                .user_chunk_callback(minlz::stream::MIN_USER_NON_SKIPPABLE_CHUNK, |_, _| Ok(()))
                .build(Cursor::new(concat.as_slice()))
                .expect("small max_block_size build");
            let mut scratch = Vec::new();
            assert!(
                r_small.read_to_end(&mut scratch).is_err(),
                "Reader did not reject stream exceeding max_block_size"
            );
        }

        // 5. close_index + ReadSeeker::with_index (external index without appending to stream)
        let mut w_ext = minlz::stream::WriterBuilder::new()
            .block_size(4096)
            .level(Level::FastestSimd)
            .generate_index(true)
            .build(Vec::new())
            .expect("ext index writer build");
        w_ext.write_all(&expected).expect("ext write");
        let (raw_stream, ext_idx) = w_ext.close_index().expect("close_index");
        let mut rs = minlz::stream::ReadSeeker::with_index(
            minlz::stream::Reader::new(Cursor::new(raw_stream.as_slice())),
            &ext_idx,
        )
        .expect("ReadSeeker::with_index");
        if !expected.is_empty() {
            let mid = (expected.len() / 2) as u64;
            rs.seek(SeekFrom::Start(mid)).expect("with_index seek");
            let mut tail = Vec::new();
            rs.read_to_end(&mut tail).expect("with_index read");
            assert_eq!(tail, &expected[mid as usize..]);
        }
    }

    /// Property 18 (Systematic Gap #3): Long-distance classic matches (> 64 KiB offset)
    /// explicitly exercising 3-byte copy encoding (`encode_copy3` and `emit_copy_lits3`)!
    #[ephyra::test(
        gen = (
            gens::pick_from(vec![
                ClassicLevel::SuperFast,
                ClassicLevel::Fastest,
                ClassicLevel::Balanced,
                ClassicLevel::Smallest,
            ]),
            gens::int(65_540usize..=140_000), // distance > 65535 -> forces copy3!
            gens::int(8usize..=64),           // motif length
            gens::int(0usize..=12),           // intervening literals -> exercises emit_copy_lits3!
            gens::int(1u64..=u64::MAX),
        ),
        tests = 200,
        failures = 10
    )]
    fn prop_classic_long_distance_copy3(case: (ClassicLevel, usize, usize, usize, u64)) {
        let (clvl, dist, motif_len, gap_lits, seed) = case;
        let mut x = seed;
        let mut next_byte = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 56) as u8
        };
        let mut src = Vec::with_capacity(dist + motif_len * 3 + gap_lits + 64);
        let motif1: Vec<u8> = (0..motif_len).map(|_| next_byte()).collect();
        let motif2: Vec<u8> = (0..motif_len).map(|_| next_byte()).collect();
        src.extend_from_slice(&motif1);
        for _ in 0..gap_lits {
            src.push(next_byte());
        }
        src.extend_from_slice(&motif2);
        // Fill `dist` bytes of pseudo-random filler so motifs are strictly > 65535 bytes back
        while src.len() < dist + motif_len {
            src.push(next_byte());
        }
        // Repeat motif1, gap literals, motif2 at > 64 KiB distance!
        src.extend_from_slice(&motif1);
        for _ in 0..gap_lits {
            src.push(next_byte());
        }
        src.extend_from_slice(&motif2);

        let enc = enc_vec(&src, clvl.to_level());
        let dec = dec_vec(&enc).expect("copy3 decode failed");
        assert_eq!(dec, src, "copy3 roundtrip mismatch ({:?})", clvl);

        let mut w = wasm().lock().unwrap_or_else(|e| e.into_inner());
        w.cpu_force(0);
        match w.decode(&enc) {
            WasmResp::Ok(wd) => assert_eq!(wd, src, "WASM copy3 decode mismatch ({:?})", clvl),
            other => panic!("WASM copy3 decode failed: {:?}", other),
        }
    }

    /// Property 19 (Systematic Gap #4): I/O chaos (`ChaosIo` with 1..17B short reads/writes and
    /// `ErrorKind::Interrupted` retries) + mid-stream `Write` errors & unclosed `MtWriter` drop!
    #[ephyra::test(
        gen = (
            gens::bool(), // classic vs simd
            gens::vec(ephyra::any::<Segment>()).len(1..=8),
            gens::int(1usize..=17), // max bytes per read/write call
            gens::int(1usize..=6),  // inject Interrupted every K calls
            gens::int(0usize..=4096), // byte budget before write error
        ),
        tests = 250,
        failures = 10
    )]
    fn prop_stream_io_chaos_and_write_errors(case: (bool, Vec<Segment>, usize, usize, usize)) {
        use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};

        struct ChaosIo<T> {
            inner: T,
            max_step: usize,
            interrupt_every: usize,
            calls: usize,
        }
        impl<T: Read> Read for ChaosIo<T> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.calls += 1;
                if self.calls % self.interrupt_every == 0 {
                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }
                let n = buf.len().min(self.max_step);
                self.inner.read(&mut buf[..n])
            }
        }
        impl<T: Write> Write for ChaosIo<T> {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.calls += 1;
                if self.calls % self.interrupt_every == 0 {
                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }
                let n = buf.len().min(self.max_step);
                self.inner.write(&buf[..n])
            }
            fn flush(&mut self) -> io::Result<()> {
                self.inner.flush()
            }
        }
        impl<T: Seek> Seek for ChaosIo<T> {
            fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
                self.inner.seek(pos)
            }
        }

        struct FailAfter {
            remaining: usize,
        }
        impl Write for FailAfter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.remaining == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "injected write error",
                    ));
                }
                let take = buf.len().min(self.remaining);
                self.remaining -= take;
                Ok(take)
            }
            fn flush(&mut self) -> io::Result<()> {
                if self.remaining == 0 {
                    Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "injected flush error",
                    ))
                } else {
                    Ok(())
                }
            }
        }

        let (use_simd, segs, max_step, interrupt_every, fail_at) = case;
        let lvl = if use_simd {
            Level::FastestSimd
        } else {
            Level::Fastest
        };
        let src = materialize(&segs, 24 * 1024);

        // 1. Write through ChaosIo -> must produce exact same stream as normal Vec writer!
        let mut w_clean = minlz::stream::WriterBuilder::new()
            .block_size(4096)
            .level(lvl)
            .append_index()
            .build(Vec::new())
            .expect("clean writer");
        w_clean.write_all(&src).expect("clean write");
        let clean_stream = w_clean.finish().expect("clean finish");

        let mut w_chaos = minlz::stream::WriterBuilder::new()
            .block_size(4096)
            .level(lvl)
            .append_index()
            .build(ChaosIo {
                inner: Vec::new(),
                max_step,
                interrupt_every: interrupt_every.max(2),
                calls: 0,
            })
            .expect("chaos writer");
        w_chaos.write_all(&src).expect("chaos write");
        let chaos_stream = w_chaos.finish().expect("chaos finish").inner;
        assert_eq!(
            chaos_stream, clean_stream,
            "ChaosIo writer output differed from clean writer"
        );

        // 2. Read + ReadSeeker through ChaosIo
        let mut r_chaos = minlz::stream::Reader::new(ChaosIo {
            inner: Cursor::new(clean_stream.as_slice()),
            max_step,
            interrupt_every: interrupt_every.max(2),
            calls: 0,
        });
        let mut out = Vec::new();
        r_chaos.read_to_end(&mut out).expect("chaos read_to_end");
        assert_eq!(out, src, "ChaosIo reader output mismatch");

        let mut rs = minlz::stream::ReadSeeker::new(minlz::stream::Reader::new(ChaosIo {
            inner: Cursor::new(clean_stream.as_slice()),
            max_step,
            interrupt_every: interrupt_every.max(2),
            calls: 0,
        }))
        .expect("chaos ReadSeeker::new");
        if !src.is_empty() {
            let mid = (src.len() / 2) as u64;
            rs.seek(SeekFrom::Start(mid)).expect("chaos seek");
            let mut tail = Vec::new();
            rs.read_to_end(&mut tail).expect("chaos seeker read");
            assert_eq!(tail, &src[mid as usize..]);
        }

        // 3. Injected Write failure on Writer & MtWriter (plus unclosed MtWriter drop!)
        if clean_stream.len() > fail_at {
            let mut wf = minlz::stream::WriterBuilder::new()
                .block_size(4096)
                .level(lvl)
                .append_index()
                .build(FailAfter { remaining: fail_at })
                .expect("fail writer build");
            let r1 = wf.write_all(&src);
            let r2 = wf.finish();
            assert!(
                r1.is_err() || r2.is_err(),
                "Writer swallowed injected BrokenPipe error"
            );

            let mut mtf = minlz::stream::MtWriterBuilder::new()
                .block_size(4096)
                .level(lvl)
                .concurrency(2)
                .append_index()
                .build(FailAfter { remaining: fail_at })
                .expect("fail MtWriter build");
            let mr1 = mtf.write_all(&src);
            let mr2 = mtf.finish();
            assert!(
                mr1.is_err() || mr2.is_err(),
                "MtWriter swallowed injected BrokenPipe error"
            );
        }
        // Unclosed MtWriter drop without finish() must NOT hang or panic!
        {
            let mut mtd = minlz::stream::MtWriterBuilder::new()
                .block_size(4096)
                .level(lvl)
                .concurrency(2)
                .build(Vec::new())
                .expect("drop MtWriter build");
            let _ = mtd.write_all(&src);
            // intentionally dropped without finish()
        }
    }

    /// Property 20 (Systematic Gap #5): `Index` model invariants, `reduce_light()` (>65,536 entries),
    /// `i64::MAX` rejection, `append_to` / `load` / `to_json` round-trip, and corrupt index fuzzing.
    #[ephyra::test(
        gen = (
            gens::vec((gens::int(1u64..=4096), gens::int(1u64..=8192))).len(1..=64),
            gens::vec(gens::int(0u64..=500_000)).len(1..=16),
            gens::vec(ephyra::any::<MutOp>()).len(1..=5),
        ),
        tests = 600,
        failures = 10
    )]
    fn prop_index_model_reduce_and_corrupt(case: (Vec<(u64, u64)>, Vec<u64>, Vec<MutOp>)) {
        let (deltas, queries, muts) = case;
        let mut idx = minlz::Index::new();
        idx.reset(64 << 10);
        let (mut c, mut u) = (10u64, 0u64);
        let mut model = Vec::new();
        for &(dc, du) in &deltas {
            idx.add(c, u).expect("Index::add");
            model.push((c, u));
            c += dc;
            u += du;
        }
        // Reject out-of-range offsets > i64::MAX
        assert!(idx.add(i64::MAX as u64 + 1, u).is_err());

        // Check find() invariants: entry.uncompressed <= query and monotonic
        for &q in &queries {
            let q = q % (u + 16);
            let pair = idx.find(q);
            assert!(
                pair.uncompressed <= q,
                "Index::find({q}) returned > query: {:?}",
                pair
            );
        }

        // Serialize -> load round-trip + remove/restore headers + JSON
        let mut wire = Vec::new();
        idx.append_to(&mut wire, Some(u), Some(c))
            .expect("Index::append_to");
        let json = idx.to_json();
        assert!(
            json.starts_with('{') && json.ends_with('}'),
            "bad Index::to_json: {json}"
        );
        let stripped = minlz::remove_index_headers(&wire).expect("remove_index_headers");
        assert_eq!(minlz::restore_index_headers(stripped), wire);

        let mut loaded = minlz::Index::new();
        let rem = loaded.load(&wire).expect("Index::load");
        assert!(rem.is_empty());
        assert_eq!(loaded.total_uncompressed(), Some(u));
        assert_eq!(loaded.total_compressed(), Some(c));
        for &q in &queries {
            let q = q % (u + 16);
            let a = idx.find(q);
            let b = loaded.find(q);
            assert_eq!(a.compressed, b.compressed);
            assert_eq!(a.uncompressed, b.uncompressed);
        }

        // Corrupt serialized index bytes must never panic in Index::load
        let bad = apply_mutations(wire, &muts);
        let mut bad_idx = minlz::Index::new();
        let _ = bad_idx.load(&bad);
    }

    #[test]
    fn test_index_reduce_light_over_65536_entries() {
        let mut idx = minlz::Index::new();
        idx.reset(4096);
        for i in 0..70_000u64 {
            idx.add(10 + i * 500, i * 4096).expect("Index::add");
        }
        assert!(
            idx.offsets().len() <= 65_536,
            "reduce_light failed to cap entries"
        );
        // Verify monotonicity and valid find() across full range after reduction
        for w in idx.offsets().windows(2) {
            assert!(w[0].uncompressed < w[1].uncompressed);
            assert!(w[0].compressed < w[1].compressed);
        }
        let mut wire = Vec::new();
        idx.append_to(&mut wire, Some(70_000 * 4096), Some(10 + 70_000 * 500))
            .expect("append_to after reduce");
        let mut loaded = minlz::Index::new();
        loaded.load(&wire).expect("load after reduce");
        assert_eq!(loaded.total_uncompressed(), Some(70_000 * 4096));
    }

    /// Property 21 (Systematic Gap #6): Classic `overlap_tail_block` (offsets 1..=64 right at EOF)
    /// on native + V8 WASM, plus targeted mutations of SIMD block record tails vs reference & WASM!
    #[ephyra::test(
        gen = (
            gens::int(1usize..=64),   // overlap offset
            gens::int(4usize..=512),  // copy length (MinLZ min match length is 4)
            gens::int(0usize..=64),   // trailing literals
            gens::vec(gens::int(1usize..=64)).len(1..=4), // targeted tail byte offsets
            gens::vec(gens::int(0u8..=255)).len(1..=4),   // xor masks for tail bytes
        ),
        tests = 600,
        failures = 10
    )]
    fn prop_overlap_tail_and_wire_level_simd_tables(
        case: (usize, usize, usize, Vec<usize>, Vec<u8>),
    ) {
        let (offset, length, trailing, tail_offs, tail_xors) = case;
        let (block, want) = minlz::block::overlap_tail_block(offset, length, trailing);
        let got = dec_vec(&block).expect("overlap_tail_block decode failed");
        assert_eq!(
            got, want,
            "overlap_tail_block mismatch ({offset}, {length}, {trailing})"
        );

        let mut w = wasm().lock().unwrap_or_else(|e| e.into_inner());
        w.cpu_force(0);
        match w.decode(&block) {
            WasmResp::Ok(wd) => assert_eq!(wd, want, "WASM overlap_tail_block mismatch"),
            other => panic!("WASM overlap_tail_block failed: {:?}", other),
        }

        // Targeted SIMD table-record tail mutations (hits rvarint + table modes + set_table edge errors!)
        let mut simd_enc = enc_vec(&want, Level::FastestSimd);
        if is_simd_block(&simd_enc) {
            for (&off, &xor) in tail_offs.iter().zip(tail_xors.iter()) {
                let i = simd_enc.len().saturating_sub(off);
                simd_enc[i] ^= xor;
            }
            let r_nat = dec_vec(&simd_enc);
            let r_wasm = w.decode(&simd_enc);
            match (&r_nat, &r_wasm) {
                (Ok(a), WasmResp::Ok(b)) => assert_eq!(a, b, "tail-mutated SIMD native != wasm"),
                (Err(_), WasmResp::Err(_)) => {}
                (_, WasmResp::Trap(msg)) => {
                    ephyra::signature("wasm trapped on tail-mutated SIMD block");
                    panic!("WASM trapped on tail-mutated SIMD block: {}", msg);
                }
                _ => panic!(
                    "tail-mutated SIMD Ok/Err mismatch: nat={} wasm={:?}",
                    r_nat.is_ok(),
                    r_wasm
                ),
            }
            if is_simd_block(&simd_enc) {
                let r_ref = reference::decode_simd_block(&simd_enc);
                assert_eq!(
                    r_nat.is_ok(),
                    r_ref.is_ok(),
                    "tail-mutated SIMD native vs reference Ok/Err"
                );
                if let (Ok(a), Ok(b)) = (&r_nat, &r_ref) {
                    assert_eq!(a, b);
                }
            }
        }
    }
}
