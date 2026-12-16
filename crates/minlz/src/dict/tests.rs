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

use super::*;

/// The public types of dictionaries can be sent and shared between threads, as the docs promise.
#[test]
fn types_are_send_sync() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Dict>();
    send_sync::<DictInfo>();
    send_sync::<DictDecoder>();
    send_sync::<DictBuilder>();
    send_sync::<DictBuild>();
    send_sync::<crate::index::StreamInfo>();
    send_sync::<crate::index::IndexEntry<'static>>();
}

fn twain10() -> Vec<u8> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/Mark.Twain-Tom.Sawyer.txt");
    std::fs::read(p).unwrap().repeat(10)
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// A stored MinLZ block of `b`, as dictionaries hold their sections.
fn stored(b: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    block::encode_uncompressed(&mut v, b);
    v
}

/// A section: its uvarint size and its bytes.
fn sec(b: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    put_uvarint(&mut v, b.len() as u64);
    v.extend_from_slice(b);
    v
}

/// Serializes a dictionary from its parts after the flags, with a correct ID: `pre` is the
/// comment section if `flags` has the comment bit, and `rest` everything after it.
fn make(flags: u8, pre: &[u8], rest: &[u8]) -> Vec<u8> {
    let mut h = xxh3::Hasher::new();
    h.write(&[flags & !FLAG_COMMENT]);
    h.write(rest);
    [&h.sum64().to_le_bytes()[..], &[flags], pre, rest].concat()
}

/// A phrase book block of `entries`.
fn book(entries: &[&[u8]]) -> Vec<u8> {
    let mut b = (entries.len() as u16).to_le_bytes().to_vec();
    b.extend(entries.iter().map(|e| e.len() as u8));
    for e in entries {
        b.extend_from_slice(e);
    }
    stored(&b)
}

/// IDs and bytes of `NewDict` and `WithComment` in Go (minio/minlz 9a8a7ce), whose comment is
/// "comment ✓ " plus `len % 7` x's. Content is Tom Sawyer repeated 10 times; small ones are
/// literal.
#[test]
fn from_content_matches_go() {
    // Miri can't read testdata, so it checks the literal cases, which still cover the IDs and
    // layout on big-endian targets.
    let text = if cfg!(miri) { Vec::new() } else { twain10() };
    let mut cases: Vec<(&[u8], Option<usize>, u64, &str)> = vec![
        (b"", None, 0x3325230e1f285505, "0555281f0e2325330000"),
        (b"a", None, 0x0f2b7b52b04c5c62, "625c4cb0527b2b0f00000061"),
        (
            b"a",
            Some(0),
            0xeeca542ebdc74773,
            "7347c7bd2e54caee0100000061",
        ),
        (
            b"hello, world",
            Some(5),
            0x534ee6a5ebe4c197,
            "97c1e4eba5e64e530105000068656c6c6f2c20776f726c64",
        ),
    ];
    if !cfg!(miri) {
        cases.extend([
            (&text[..4096], None, 0x88901b4ce0692579, ""),
            (&text[..4096], Some(4095), 0xfd7884a63ccc6210, ""),
            (&text[..128 << 10], Some(1000), 0x5f73fa2676f511e7, ""),
        ]);
    }
    let commented = [
        "0555281f0e232533080e0000636f6d6d656e7420e29c932000",
        "625c4cb0527b2b0f080f0000636f6d6d656e7420e29c932078000061",
        "7347c7bd2e54caee090f0000636f6d6d656e7420e29c93207800000061",
        "97c1e4eba5e64e5309130000636f6d6d656e7420e29c9320787878787805000068656c6c6f2c20776f726c64",
        "792569e04c1b9088080f0000636f6d6d656e7420e29c932078000050726f647563656420627920446176696420576964",
        "1062cc3ca68478fd090f0000636f6d6d656e7420e29c932078ff1f000050726f64756365642062792044617669642057",
        "e711f57626fa735f09120000636f6d6d656e7420e29c932078787878e807000050726f64756365642062792044617669",
    ];
    for (&(content, repeat, id, bytes), prefix) in cases.iter().zip(commented) {
        let d = Dict::from_content(content, repeat).unwrap();
        assert_eq!(d.id(), id, "len {} repeat {repeat:?}", content.len());
        if !bytes.is_empty() {
            assert_eq!(d.as_bytes(), unhex(bytes));
        }
        assert_eq!(d.content().bytes(), content);
        assert_eq!(d.info().repeat_position, repeat);
        let text = format!("comment ✓ {}", "x".repeat(content.len() % 7));
        let c = d.with_comment(&text).unwrap();
        assert_eq!(c.id(), id);
        assert_eq!(c.comment(), text);
        assert!(c.as_bytes().starts_with(&unhex(prefix)));
        assert_eq!(c.bare(), d.as_bytes());
        assert_eq!(c.with_comment("").unwrap().as_bytes(), d.as_bytes());
        assert_eq!(Dict::parse(c.as_bytes()).unwrap().comment(), text);
    }
}

#[test]
fn from_content_limits() {
    let big = vec![0; MAX_DICT_CONTENT_SIZE + 1];
    assert_eq!(
        Dict::from_content(&big, None).unwrap_err(),
        Error::DictTooLarge
    );
    assert!(matches!(
        Dict::from_content(b"ab", Some(2)),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        Dict::from_content(b"", Some(0)),
        Err(Error::InvalidInput(_))
    ));
    let d = Dict::from_content(&big[1..], Some(0)).unwrap();
    assert_eq!(d.repeat(), MAX_DICT_CONTENT_SIZE);
    assert!(matches!(
        d.with_comment(&"x".repeat(MAX_COMMENT + 1)),
        Err(Error::InvalidInput(_))
    ));
    assert!(d.with_comment(&"x".repeat(MAX_COMMENT)).is_ok());
}

#[test]
fn phrase_book() {
    let entries: &[&[u8]] = &[b"alpha", b"", &[7; 64], b"beta"];
    let rest = [sec(&book(entries)), stored(b"content")].concat();
    let d = Dict::parse(&make(FLAG_PHRASES, &[], &rest)).unwrap();
    let p = d.phrases().unwrap();
    assert_eq!(p.count(), 4);
    for (i, e) in entries.iter().enumerate() {
        assert_eq!(p.entry(i as u16), *e);
    }
    assert_eq!(p.entry(4), b"");
    assert_eq!(p.entry(65535), b"");
    let info = d.info();
    assert_eq!(
        (info.phrase_entries, info.phrase_bytes),
        (Some(4), Some(73))
    );
    assert_eq!(info.repeat_position, None);
    assert!(p.book().ends_with(&[0; PAD]));

    // A count of 0 is a phrase book too.
    let d = Dict::parse(&make(
        FLAG_PHRASES,
        &[],
        &[sec(&book(&[])), stored(b"")].concat(),
    ))
    .unwrap();
    assert_eq!(d.info().phrase_entries, Some(0));
}

#[test]
fn parse_rejects() {
    let content = stored(b"content");
    let ok = make(0, &[], &content);
    assert!(Dict::parse(&ok).is_ok());
    let comment = sec(&stored("note".as_bytes()));

    let mut bad_id = ok.clone();
    bad_id[0] ^= 1;
    let long_entry: &[u8] = &[1; 65];
    let cases: &[(&str, Vec<u8>)] = &[
        ("empty", vec![]),
        ("too short", ok[..9].to_vec()),
        ("bad ID", bad_id),
        ("reserved flag", make(0x10, &[], &content)),
        (
            "repeat at content size",
            make(FLAG_REPEAT, &[], &[&[7][..], &content].concat()),
        ),
        (
            "repeat too large",
            make(
                FLAG_REPEAT,
                &[],
                &[&[0x80, 0x80, 0x08][..], &content].concat(),
            ),
        ),
        ("repeat without content", make(FLAG_REPEAT, &[], &[0, 0])),
        (
            "section past end",
            make(FLAG_PHRASES, &[], &[&[0x7f][..], &content].concat()),
        ),
        (
            "section varint too long",
            make(FLAG_TABLES, &[], &[0x80; 11]),
        ),
        ("no content", make(0, &[], &[])),
        ("content 00 00", make(0, &[], &[0, 0])),
        ("content not MinLZ", make(0, &[], &[1, 2, 3])),
        (
            "content too large",
            make(0, &[], &stored(&vec![0; MAX_DICT_CONTENT_SIZE + 1])),
        ),
        (
            "entry longer than 64",
            make(
                FLAG_PHRASES,
                &[],
                &[sec(&book(&[long_entry])), content.clone()].concat(),
            ),
        ),
        (
            "phrase book short",
            make(
                FLAG_PHRASES,
                &[],
                &[sec(&stored(&[3, 0, 1])), content.clone()].concat(),
            ),
        ),
        (
            "phrase book extra byte",
            make(
                FLAG_PHRASES,
                &[],
                &[sec(&stored(&[1, 0, 2, b'a', b'b', b'c'])), content.clone()].concat(),
            ),
        ),
        (
            "phrase book missing byte",
            make(
                FLAG_PHRASES,
                &[],
                &[sec(&stored(&[1, 0, 2, b'a'])), content.clone()].concat(),
            ),
        ),
        (
            "phrase book one byte",
            make(
                FLAG_PHRASES,
                &[],
                &[sec(&stored(&[0])), content.clone()].concat(),
            ),
        ),
        (
            "comment not UTF-8",
            make(FLAG_COMMENT, &sec(&stored(&[0xff])), &content),
        ),
        (
            "comment too long",
            make(
                FLAG_COMMENT,
                &sec(&stored(&vec![b'x'; MAX_COMMENT + 1])),
                &content,
            ),
        ),
        ("comment past end", make(FLAG_COMMENT, &[0x7f], &content)),
        ("ID covers comment", {
            let mut b = make(0, &[], &content);
            b[ID_SIZE] = FLAG_COMMENT;
            b.splice(ID_SIZE + 1..ID_SIZE + 1, comment.iter().copied());
            let id = xxh3::hash(&b[ID_SIZE..]);
            b[..ID_SIZE].copy_from_slice(&id.to_le_bytes());
            b
        }),
    ];
    for (name, b) in cases {
        let err = Dict::parse(b).expect_err(name);
        let want_unsupported = *name == "reserved flag";
        assert_eq!(
            err == Error::Unsupported,
            want_unsupported,
            "{name}: {err:?}"
        );
    }
    // The same comment with the right ID parses.
    assert!(Dict::parse(&make(FLAG_COMMENT, &comment, &content)).is_ok());
}

#[test]
fn block_header() {
    let d = Dict::from_content(b"some content", None).unwrap();
    let hdr = |v: u64, rest: &[u8]| {
        let mut b = vec![0];
        put_uvarint(&mut b, v);
        b.extend_from_slice(rest);
        b
    };
    let b = hdr(3 << 24 | 5, &[1, 2]);
    let h = d.block_header(&b).unwrap().unwrap();
    assert_eq!(
        (h.typ, h.size, h.header.len(), h.body),
        (3, 5, 6, &[1u8, 2][..])
    );
    // Types 0 and 1, and anything but a MinLZ block, are left to the plain decoder.
    for b in [hdr(5, &[1]), hdr(1 << 24 | 5, &[1]), vec![1, 2, 3], vec![0]] {
        assert!(d.block_header(&b).unwrap().is_none());
    }
    assert_eq!(
        d.block_header(&hdr(6 << 24 | 5, &[1])).err(),
        Some(Error::Unsupported)
    );
    assert!(d.block_header(&hdr(3 << 24, &[1])).is_err());
    let max = (MAX_BLOCK_SIZE - d.content_size()) as u64;
    assert!(d.block_header(&hdr(3 << 24 | max, &[1])).unwrap().is_some());
    assert!(d.block_header(&hdr(3 << 24 | (max + 1), &[1])).is_err());
    // Types 4 and 5 need a phrase book.
    assert!(d.block_header(&hdr(5 << 24 | 5, &[1])).is_err());

    // The plain decoder asks for a dictionary.
    for t in 2..=5u64 {
        let mut out = Vec::new();
        assert_eq!(
            crate::decode(&mut out, &hdr(t << 24 | 5, &[1])),
            Err(Error::DictMissing)
        );
    }
}

#[test]
fn id_display() {
    assert_eq!(
        IdDisplay(0x36807aae2472a609).to_string(),
        "3680-7aae-2472-a609"
    );
    assert_eq!(IdDisplay(1).to_string(), "0000-0000-0000-0001");
}

/// Without content, blocks don't use the dictionary, and decode with it.
#[test]
#[cfg_attr(miri, ignore = "reads testdata")]
fn plain_blocks_roundtrip() {
    let text = twain10();
    let d = Dict::from_content(&[], None).unwrap();
    for level in [Level::Fastest, Level::BalancedSimd] {
        let mut enc = Vec::new();
        d.encode(&mut enc, &text[1000..20000], level, None).unwrap();
        let mut out = vec![9];
        d.append_decoded(&mut out, &enc).unwrap();
        assert_eq!(&out[1..], &text[1000..20000]);
    }
}

impl Dict {
    /// A dictionary of `content` with the repeat position `rep`, if any, and a phrase book of
    /// `entries`.
    pub(crate) fn with_phrases(content: &[u8], rep: Option<usize>, entries: &[&[u8]]) -> Dict {
        let mut rest = Vec::new();
        if let Some(r) = rep {
            put_uvarint(&mut rest, r as u64);
        }
        rest.extend(sec(&book(entries)));
        rest.extend(stored(content));
        let flags = FLAG_PHRASES | if rep.is_some() { FLAG_REPEAT } else { 0 };
        Dict::parse(&make(flags, &[], &rest)).unwrap()
    }
}
