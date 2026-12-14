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

//! Indexes of the Go streams with dictionaries in `tests/fixtures/dict.zip`: `index_stream` makes
//! the index that Go's `IndexStream` makes, and `Index::load_stream` joins indexes as Go's
//! `LoadStream` does (`SPEC.md` 4.12.1).
//!
//! The expected bytes and JSON were printed by a throwaway Go program at Go 9a8a7ce:
//! `IndexStream` of each stream as hex, and `LoadStream` followed by `Index.JSON`.

use std::collections::HashMap;
use std::io::Cursor;

use minlz::{Dict, Index, index_stream};

#[allow(dead_code)]
#[path = "../src/unzip.rs"]
mod unzip;

fn fixtures() -> HashMap<String, Vec<u8>> {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dict.zip");
    let z = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    unzip::unzip(&z).into_iter().collect()
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Go's `IndexStream` of each stream.
const GO_INDEXES: [(&str, &str); 5] = [
    (
        "embed-L2",
        "413700006d5a4944780080c025f2b10f8080080a00ba8008cdb602f99901eb4ec52702008701c26fbf6e0c0fdfc2a480083b000000007844495a6d",
    ),
    (
        "id-L6",
        "412c00006d5a4944780080c025f8a60480801e04002ee3c90b0200c80141b4e0b15c90aa5b0030000000007844495a6d",
    ),
    (
        "id-L3-index",
        "413300006d5a4944780080c025b6a80780c0070a002ecda402a19301f147fb25020086013c906f9924a1d04f0037000000007844495a6d",
    ),
    (
        "embed-S5",
        "413b00006d5a4944780080c02590e4068080060e00bcfd01c39d02fb91018744d7239d15bb080200c601a182020de00fc245a6fd013f000000007844495a6d",
    ),
    (
        "concat",
        "415600006d5a4944780080c0709eec1b8080080e010000000000808023808016ba8008cdb602f99901eb4ec527eec207df870204008701c26fbf6e0c0fdfc2a48008a6c517c80141b4e0b15c90aa5b005a000000007844495a6d",
    ),
];

#[test]
fn index_stream_as_go() {
    let f = fixtures();
    for (name, want) in GO_INDEXES {
        let got = index_stream(&f[&format!("streams/{name}.mz")][..])
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(hex(&got), want, "{name}");
    }
}

/// The streams the indexes list: their offsets, block sizes, SIMD flags and dictionary chunks.
#[test]
fn index_stream_lists_go_streams() {
    let f = fixtures();
    let dict = |name: &str| Dict::parse(&f[&format!("dicts/{name}.mzd")]).unwrap();
    // 0x21 chunks embed the dictionaries, which have no comment, as stored.
    let embedded = |d: Dict| (Some(d.id()), Some(4 + d.as_bytes().len()));
    let by_id = |d: Dict| (Some(d.id()), None);
    type Listed = (u64, usize, bool, (Option<u64>, Option<usize>));
    let cases: [(&str, Vec<Listed>); 5] = [
        (
            "embed-L2",
            vec![(0, 128 << 10, false, embedded(dict("c64k")))],
        ),
        ("id-L6", vec![(0, 256 << 10, true, by_id(dict("L6")))]),
        (
            "id-L3-index",
            vec![(0, 64 << 10, false, by_id(dict("c4k")))],
        ),
        ("embed-S5", vec![(0, 64 << 10, true, embedded(dict("S5")))]),
        // The stream without a dictionary in the middle has no entry.
        (
            "concat",
            vec![
                (0, 128 << 10, false, embedded(dict("c64k"))),
                (192851, 256 << 10, true, by_id(dict("L6"))),
            ],
        ),
    ];
    for (name, want) in cases {
        let s = &f[&format!("streams/{name}.mz")];
        let mut ix = Index::new();
        ix.load(&index_stream(&s[..]).unwrap()).unwrap();
        let got: Vec<Listed> = ix
            .streams()
            .iter()
            .map(|s| {
                let d = (s.dict_id(), s.dict_chunk_size());
                (s.offset(), s.max_block_size(), s.simd(), d)
            })
            .collect();
        assert_eq!(got, want, "{name}");
        // Each listed stream starts with its identifier, the dictionary chunk after it.
        for st in ix.streams() {
            let at = st.offset() as usize;
            assert_eq!(&s[at + 4..at + 9], b"MinLz", "{name}");
            assert_eq!(&s[at + 9..at + 9 + st.identifier().len()], st.identifier());
            let dc = at + 9 + st.identifier().len();
            assert_eq!(
                s[dc],
                if st.dict_chunk_size().is_some() {
                    0x21
                } else {
                    0x22
                }
            );
            assert_eq!(
                &s[dc + 4..dc + 12],
                &st.dict_id().unwrap().to_le_bytes()[..]
            );
        }
        for e in ix.offsets() {
            let entry = ix.find_entry(e.uncompressed).unwrap();
            assert_eq!(
                (entry.compressed, entry.uncompressed),
                (e.compressed, e.uncompressed)
            );
            let st = entry.stream.expect("entry without a stream");
            assert!(e.compressed > st.offset(), "{name}");
        }
    }
}

/// Go's `LoadStream` of `id-L3-index.mz`, which ends with the 0x41 index of Go's writer.
const GO_WRITER_INDEX: &str = r#"{
  "total_uncompressed": 307200,
  "total_compressed": 59885,
  "offsets": [
    {
      "compressed": 23,
      "uncompressed": 0
    }
  ],
  "streams": [
    {
      "offset": 0,
      "max_block_size": 65536,
      "dict_id": "4fd0-a124-996f-903c"
    }
  ],
  "est_block_uncompressed": 1966080
}"#;

/// Go's `LoadStream` of `embed-L2.mz`, its index, `concat.mz`, its index, and `id-L3-index.mz`.
const GO_JOINED: &str = r#"{
  "total_uncompressed": 1536000,
  "total_compressed": 414218,
  "offsets": [
    {
      "compressed": 65565,
      "uncompressed": 0
    },
    {
      "compressed": 78454,
      "uncompressed": 65536
    },
    {
      "compressed": 91430,
      "uncompressed": 131072
    },
    {
      "compressed": 104287,
      "uncompressed": 196608
    },
    {
      "compressed": 117136,
      "uncompressed": 262144
    },
    {
      "compressed": 191697,
      "uncompressed": 307200
    },
    {
      "compressed": 204586,
      "uncompressed": 372736
    },
    {
      "compressed": 217562,
      "uncompressed": 438272
    },
    {
      "compressed": 230419,
      "uncompressed": 503808
    },
    {
      "compressed": 243268,
      "uncompressed": 569344
    },
    {
      "compressed": 319006,
      "uncompressed": 921600
    },
    {
      "compressed": 347052,
      "uncompressed": 1167360
    },
    {
      "compressed": 354356,
      "uncompressed": 1228800
    }
  ],
  "streams": [
    {
      "offset": 0,
      "max_block_size": 131072,
      "dict_id": "c2df-0f0c-6ebf-6fc2",
      "dict_size": 65554
    },
    {
      "offset": 126132,
      "max_block_size": 131072,
      "dict_id": "c2df-0f0c-6ebf-6fc2",
      "dict_size": 65554
    },
    {
      "offset": 318983,
      "max_block_size": 262144,
      "simd": true,
      "dict_id": "5baa-905c-b1e0-b441"
    },
    {
      "offset": 354333,
      "max_block_size": 65536,
      "dict_id": "4fd0-a124-996f-903c"
    }
  ],
  "est_block_uncompressed": 1966080
}"#;

#[test]
fn load_stream_as_go() {
    let f = fixtures();
    let s = |name: &str| &f[&format!("streams/{name}.mz")][..];
    let mut ix = Index::new();
    ix.load_stream(&mut Cursor::new(s("id-L3-index"))).unwrap();
    assert_eq!(ix.to_json(), GO_WRITER_INDEX);

    let (embed, concat) = (s("embed-L2"), s("concat"));
    let file = [
        embed,
        &index_stream(embed).unwrap(),
        concat,
        &index_stream(concat).unwrap(),
        s("id-L3-index"),
    ]
    .concat();
    let mut ix = Index::new();
    ix.load_stream(&mut Cursor::new(&file)).unwrap();
    assert_eq!(ix.to_json(), GO_JOINED);
    // Every entry is in the listed stream before it, after the stream's dictionary chunk.
    for e in ix.offsets() {
        let st = ix.find_entry(e.uncompressed).unwrap().stream.unwrap();
        let k = ix.streams().partition_point(|s| s.offset() <= e.compressed) - 1;
        assert!(std::ptr::eq(st, &ix.streams()[k]));
        let start = 4 + 5 + st.identifier().len() + st.dict_chunk_size().unwrap_or(4 + 8);
        assert!(e.compressed >= st.offset() + start as u64);
    }
}
