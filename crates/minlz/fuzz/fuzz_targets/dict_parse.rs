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

//! Go's `FuzzParseDict`: the input is a dictionary, whose ID is set to the hash of the rest
//! first, as mutants would almost never pass the ID check. `Dict::parse` and the reference
//! parser must agree on accepting it, and on its ID, content, repeat position, comment, phrase
//! book entries and dictionary tables. An accepted dictionary must keep its bytes and its ID with
//! another comment and without one, and the dictionaries `with_comment` makes must parse alike.
//!
//! Seeds: dictionaries, see `RUNBOOK.md` §1.
//!
//! Run with `cargo +nightly fuzz run dict_parse -- -max_total_time=60`.

#![no_main]

mod common;

use libfuzzer_sys::fuzz_target;
use minlz::Dict;
use minlz::reference::parse_dict;

const COMMENT: &str = "a fuzz comment, é\n";

fuzz_target!(|data: &[u8]| {
    let b = common::fix_id(data);
    let (d, rd) = (Dict::parse(&b), parse_dict(&b));
    assert_eq!(
        d.is_ok(),
        rd.is_ok(),
        "{:?}, reference {:?}",
        d.as_ref().err(),
        rd.as_ref().err()
    );
    let (Ok(d), Ok(rd)) = (d, rd) else {
        return;
    };
    assert_eq!(d.id(), u64::from_le_bytes(b[..8].try_into().unwrap()));
    assert_eq!(d.id(), rd.id(), "ID");
    assert!(d.as_bytes() == b, "bytes");
    assert_eq!(d.comment(), rd.comment(), "comment");

    let s = d.fuzz_sections();
    assert!(s.content == rd.content(), "content");
    assert_eq!(s.repeat, rd.repeat_offset(), "repeat offset");
    let entries = rd
        .entries()
        .map(|e| e.iter().map(Vec::as_slice).collect::<Vec<_>>());
    assert!(s.entries == entries, "phrase book entries");
    let tables = rd
        .tables()
        .map(|ts| ts.iter().map(|t| t.lens).collect::<Vec<_>>());
    assert!(s.tables == tables, "dictionary tables");
    let info = d.info();
    assert_eq!(info.content_size, s.content.len());
    assert_eq!(
        info.repeat_position,
        rd.repeat_position(),
        "repeat position"
    );
    assert_eq!(info.phrase_entries, entries.as_ref().map(Vec::len));
    let bytes = entries.as_ref().map(|e| e.iter().map(|e| e.len()).sum());
    assert_eq!(info.phrase_bytes, bytes, "phrase bytes");
    assert_eq!(info.tables, tables.each_ref().map(Vec::len), "table counts");
    assert_eq!(info.comment_size, d.comment().len());

    let bare = d.with_comment("").expect("without the comment");
    let want = common::without_comment(&b).unwrap_or(b);
    assert!(bare.as_bytes() == want, "bytes without the comment");
    let c = d.with_comment(COMMENT).expect("with a comment");
    assert!(
        c.with_comment("").unwrap().as_bytes() == want,
        "comment added and removed"
    );
    for (e, text) in [(bare, ""), (c, COMMENT)] {
        assert_eq!(
            (e.id(), e.comment()),
            (d.id(), text),
            "with comment {text:?}"
        );
        let p = Dict::parse(e.as_bytes()).expect("parse with comment");
        assert!(p.as_bytes() == e.as_bytes() && p.id() == d.id() && p.comment() == text);
        let r = parse_dict(e.as_bytes()).expect("reference parse with comment");
        assert_eq!(
            (r.id(), r.comment()),
            (d.id(), text),
            "reference with comment {text:?}"
        );
    }
});
