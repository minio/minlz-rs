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

//! `--enc.opts`: the encoder options of Go's `mz c -enc.opts`.

use minlz::EncodeOptions;

type Setter = fn(EncodeOptions, u8) -> EncodeOptions;

/// The keys of `--enc.opts`, the largest step of each (0 for an option without steps), and the
/// setter of its step.
pub const KEYS: [(&str, u8, Setter); 13] = [
    ("noov", 3, EncodeOptions::no_overlap),
    ("split", 2, EncodeOptions::split_long),
    ("maxlen", 3, EncodeOptions::max_length),
    ("ent", 6, EncodeOptions::entropy_limit),
    ("opcost", 4, EncodeOptions::op_cost),
    ("near", 0, |o, n| o.near_align(n > 0)),
    ("shape", 0, |o, n| o.shape_tables(n > 0)),
    ("backref", 3, EncodeOptions::limit_back_ref),
    ("minmatch", 5, EncodeOptions::min_match),
    ("nodelta", 0, |o, n| o.delta(n == 0)),
    ("bigchunks", 0, |o, n| o.big_chunks(n > 0)),
    ("smallchunks", 0, |o, n| o.small_chunks(n > 0)),
    ("lits", 0, |o, n| o.literals_only(n > 0)),
];

/// The indexes in [`KEYS`] of `bigchunks` and `smallchunks`, which exclude each other.
const CHUNK_KEYS: [usize; 2] = [10, 11];

/// A step of each option of [`KEYS`], 0 for off (Go's `encSteps`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Steps(pub [u8; KEYS.len()]);

impl Steps {
    /// Sets option i to step n. A chunk size that is on turns the other off, as the library
    /// takes the last.
    pub fn set(&mut self, i: usize, n: u8) {
        self.0[i] = n;
        if let Some(j) = CHUNK_KEYS.iter().position(|&k| k == i)
            && n > 0
        {
            self.0[CHUNK_KEYS[1 - j]] = 0;
        }
    }

    /// The options of the steps.
    pub fn opts(self) -> EncodeOptions {
        KEYS.iter()
            .zip(self.0)
            .filter(|&(_, n)| n > 0)
            .fold(EncodeOptions::new(), |o, ((_, _, set), n)| set(o, n))
    }

    /// How many options the steps set, and the sum of their steps.
    pub fn count(self) -> (usize, usize) {
        let on = self.0.iter().filter(|&&n| n > 0);
        (on.clone().count(), on.map(|&n| usize::from(n)).sum())
    }
}

/// The steps as `--enc.opts` takes them, or `(none)`.
impl std::fmt::Display for Steps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s: Vec<String> = KEYS
            .iter()
            .zip(self.0)
            .filter(|&(_, n)| n > 0)
            .map(|((key, max, _), n)| match max {
                0 => key.to_string(),
                _ => format!("{key}={n}"),
            })
            .collect();
        match s.is_empty() {
            true => f.write_str("(none)"),
            false => f.write_str(&s.join(",")),
        }
    }
}

/// Parses an `--enc.opts` value, such as `split=1,ent=2,shape`, as Go's `parseEncOpts`: a key
/// alone is step 1, and a key may be given once.
pub fn parse(s: &str) -> Result<EncodeOptions, String> {
    parse_steps(s).map(Steps::opts)
}

/// [`parse`], returning the steps.
pub fn parse_steps(s: &str) -> Result<Steps, String> {
    let (mut steps, mut seen) = (Steps::default(), 0u16);
    for kv in s.split(',').map(str::trim).filter(|kv| !kv.is_empty()) {
        let (k, v) = match kv.split_once('=') {
            Some((k, v)) => (k.trim(), Some(v.trim())),
            None => (kv, None),
        };
        let i = KEYS
            .iter()
            .position(|o| o.0 == k)
            .ok_or_else(|| format!("unknown option {k:?}"))?;
        if seen & 1 << i != 0 {
            return Err(format!("{k} given twice"));
        }
        seen |= 1 << i;
        let top = KEYS[i].1.max(1);
        let n = match v {
            None => 1,
            // Go's strconv.ParseUint takes no sign.
            Some(v) => v
                .parse::<u8>()
                .ok()
                .filter(|&n| n <= top && !v.starts_with('+'))
                .ok_or_else(|| format!("{kv}: must be 0 to {top}"))?,
        };
        steps.set(i, n);
    }
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use minlz::Level;

    /// Go's `TestEncOpts`, with the options each value gives.
    #[test]
    fn parse_values() {
        let none = EncodeOptions::new();
        for (s, want) in [
            ("", Ok(none)),
            (" , ,", Ok(none)),
            ("shape=0,ent=0", Ok(none)),
            (
                "split=1,ent=2,shape",
                Ok(none.split_long(1).entropy_limit(2).shape_tables(true)),
            ),
            (
                "shape, minmatch=4 ,noov",
                Ok(none.no_overlap(1).shape_tables(true).min_match(4)),
            ),
            ("split", Ok(none.split_long(1))),
            (
                "opcost=4,near=1,backref=3",
                Ok(none.op_cost(4).near_align(true).limit_back_ref(3)),
            ),
            (
                "maxlen=03,nodelta,lits",
                Ok(none.max_length(3).delta(false).literals_only(true)),
            ),
            ("nodelta=0", Ok(none)),
            ("foo", Err(r#"unknown option "foo""#)),
            ("=1", Err(r#"unknown option """#)),
            ("split=3", Err("split=3: must be 0 to 2")),
            (
                "split = 1, shape",
                Ok(none.split_long(1).shape_tables(true)),
            ),
            ("split=1,split=0", Err("split given twice")),
            ("bigchunks,smallchunks", Ok(none.small_chunks(true))),
            ("smallchunks,bigchunks", Ok(none.big_chunks(true))),
            ("smallchunks,bigchunks=0", Ok(none.small_chunks(true))),
            ("bigchunks,smallchunks=0", Ok(none.big_chunks(true))),
            ("shape=2", Err("shape=2: must be 0 to 1")),
            ("ent=-1", Err("ent=-1: must be 0 to 6")),
            ("ent=+1", Err("ent=+1: must be 0 to 6")),
            ("ent=x", Err("ent=x: must be 0 to 6")),
            ("ent=", Err("ent=: must be 0 to 6")),
            ("ent=256", Err("ent=256: must be 0 to 6")),
        ] {
            assert_eq!(parse(s), want.map_err(String::from), "{s:?}");
        }
    }

    /// Steps print as `--enc.opts` takes them, in the order of [`KEYS`].
    #[test]
    fn steps_print_as_parsed() {
        assert_eq!(CHUNK_KEYS.map(|i| KEYS[i].0), ["bigchunks", "smallchunks"]);
        assert_eq!(Steps::default().to_string(), "(none)");
        for s in [
            "split=1,shape",
            "noov=3,ent=6,near,minmatch=5,smallchunks",
            "lits",
        ] {
            let st = parse_steps(s).unwrap();
            assert_eq!(
                (st.to_string(), st.opts()),
                (s.to_string(), parse(s).unwrap())
            );
        }
        assert_eq!(parse_steps("split=2,ent=3,shape").unwrap().count(), (3, 6));
    }

    /// The largest step of each key is the library's.
    #[test]
    fn steps_are_the_librarys() {
        let mut dst = Vec::new();
        for (key, max, set) in KEYS {
            let o = set(EncodeOptions::new(), max.max(1));
            assert!(
                minlz::encode_opt(&mut dst, b"abcabcabc", Level::BalancedSimd, &o).is_ok(),
                "{key}={}",
                max.max(1)
            );
            let o = set(EncodeOptions::new(), max + 1);
            assert!(
                max == 0
                    || minlz::encode_opt(&mut dst, b"abcabcabc", Level::BalancedSimd, &o).is_err(),
                "{key}={}",
                max + 1
            );
        }
    }
}
