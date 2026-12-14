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

//! Go's `TestDictPhraseChains` and `TestDictPhraseTab` (`dict_test.go`).

use super::*;
use crate::Dict;

/// SplitMix64. Go's tests use math/rand; the exact values don't matter.
struct Rng(u64);

impl Rng {
    fn intn(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }

    /// n bytes of the alphabet.
    fn word(&mut self, alphabet: &[u8], n: usize) -> Vec<u8> {
        (0..n)
            .map(|_| alphabet[self.intn(alphabet.len())])
            .collect()
    }
}

/// The alphabet of Go's `testDictContent`, so entries share their first bytes.
const CONTENT: &[u8] = b"aaabbcdef\x00\xff";

/// n entries of every length, from CONTENT. Go's `testDictEntries`.
fn entries(rng: &mut Rng, n: usize) -> Vec<Vec<u8>> {
    (0..n)
        .map(|i| {
            let l = match i {
                0..10 => [0, 1, 2, 31, 32, 33, 63, 64, 0, 7][i],
                _ => rng.intn(65),
            };
            rng.word(CONTENT, l)
        })
        .collect()
}

fn dict_of(ents: &[Vec<u8>]) -> Dict {
    Dict::with_phrases(
        &[],
        None,
        &ents.iter().map(Vec::as_slice).collect::<Vec<_>>(),
    )
}

/// TestDictPhraseChains: a walk looks at the first CHAIN_MAX entries of the hash of 4 bytes,
/// longest first, then lowest number first, and longest returns the first that is there. The
/// book has a chain longer than CHAIN_MAX, entries of every length, and first bytes that share
/// hashes.
#[test]
#[cfg_attr(miri, ignore = "slow")]
fn phrase_chains() {
    let mut rng = Rng(1);
    let mut ents = entries(&mut rng, 2000);
    for i in 0..100 {
        let tail = rng.word(CONTENT, i % 61);
        ents.push([&b"abcd"[..], &tail].concat());
    }
    let d = dict_of(&ents);
    let p = d.phrases().unwrap();
    let c = p.chains();
    // The entries of each hash, longest first, then by number.
    let mut chains = std::collections::HashMap::<usize, Vec<usize>>::new();
    for (i, e) in ents.iter().enumerate() {
        if e.len() >= MIN_ENTRY {
            let first = load64(&[&e[..], &[0; 8]].concat(), 0);
            chains.entry(c.c.hasher.hash(first)).or_default().push(i);
        }
    }
    for w in chains.values_mut() {
        w.sort_by_key(|&i| std::cmp::Reverse(ents[i].len()));
    }
    let mut src = Vec::new();
    for _ in 0..3000 {
        let e = &ents[rng.intn(ents.len())];
        if rng.intn(4) > 0 {
            src.extend_from_slice(&e[..rng.intn(e.len() + 1)]);
        } else {
            let n = rng.intn(10);
            src.extend(rng.word(CONTENT, n));
        }
    }
    let mut longest_found = 0;
    for at in 0..=src.len() - 8 {
        let cv = load64(&src, at);
        let w = chains
            .get(&c.c.hasher.hash(cv))
            .map_or(&[][..], |w| &w[..w.len().min(CHAIN_MAX)]);
        let ch = c.chain(cv);
        assert_eq!(ch.len(), w.len(), "position {at}: walk length");
        let mut want = (0, 0);
        for (e, &i) in ch.iter().zip(w) {
            assert!(
                e.idx as usize == i && e.n as usize == ents[i].len(),
                "position {at}: entry {} of the walk, want {i}",
                e.idx
            );
            if want.1 == 0 && src[at..].starts_with(&ents[i]) {
                want = (i, ents[i].len());
            }
        }
        assert_eq!(c.longest(&src, at), want, "position {at}");
        longest_found += usize::from(want.1 > 8);
    }
    assert!(longest_found > 20, "{longest_found} entries over 8 bytes");
}

/// TestDictPhraseTab: the slot of each hash holds the entry of 6 bytes or more, and as many as
/// the hash reads, of the lowest number with that hash, and `at` returns it where it is.
#[test]
#[cfg_attr(miri, ignore = "slow")]
fn phrase_tab() {
    const ALPHA: &[u8] = b"ab-\"0";
    let mut rng = Rng(3);
    for count in [40, 3000, 30000] {
        let ents: Vec<Vec<u8>> = (0..count)
            .map(|_| {
                let (a, b) = (rng.intn(4), rng.intn(3) * rng.intn(28));
                [rng.word(ALPHA, 4), rng.word(ALPHA, a), rng.word(ALPHA, b)].concat()
            })
            .collect();
        let d = dict_of(&ents);
        let p = d.phrases().unwrap();
        let mut src = Vec::new();
        while src.len() < 1 << 15 {
            let mut e = ents[rng.intn(count)].clone();
            match rng.intn(3) {
                0 => {
                    let n = rng.intn(10);
                    src.extend(rng.word(ALPHA, n));
                }
                1 => {
                    // All but one byte of an entry.
                    let i = rng.intn(e.len());
                    e[i] ^= 1;
                    src.extend(e);
                }
                _ => src.extend(e),
            }
        }
        let mut found = 0;
        for hash in 4..=8 {
            for bits in [8, 13] {
                let (x, h) = (p.key_tab(hash, bits), Hasher::new(hash, bits));
                // The entry of each slot.
                let mut slot = vec![None; 1 << bits];
                for (i, e) in ents.iter().enumerate() {
                    let k = &mut slot[h.hash(load64(&[&e[..], &[0; 8]].concat(), 0))];
                    if e.len() >= KEY_MIN.max(hash as usize) && k.is_none() {
                        *k = Some(i);
                    }
                }
                for pos in 0..=src.len() - 8 {
                    let k = h.hash(load64(&src, pos));
                    let want = match slot[k] {
                        Some(i) if src[pos..].starts_with(&ents[i]) => (i, ents[i].len()),
                        _ => (0, 0),
                    };
                    let got = x.at(&src, pos, load64(&src, pos), x.t[k]);
                    assert_eq!(
                        got, want,
                        "{count} entries, hash {hash}, {bits} bits, position {pos}"
                    );
                    found += usize::from(want.1 > 0);
                }
            }
        }
        assert!(found > 1000, "{count} entries: {found} found");
    }
}
