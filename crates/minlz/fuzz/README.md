# minlz fuzz harness

Twelve [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) targets: ports of
the Go fuzzers (`fuzz_test.go`, `internal/pivco`) plus an index-level
robustness target. Go's search fuzzers have no counterpart (no block search
in Rust).

| Target                     | Go fuzzer                | What it checks                                                                |
|----------------------------|--------------------------|-------------------------------------------------------------------------------|
| `decode_arbitrary`         | `FuzzDecodeBlock`        | Block decoder never panics or reads OOB; garbage in dst does not change the output; `decoded_len` agrees; SIMD blocks decode as the reference decoder does, and on every exec tier. |
| `roundtrip`                | `FuzzEncodingBlocks`     | Block encode at every classic and SIMD level (≤ 8 MiB) stays within `max_encoded_len` and decodes back, SIMD blocks on every exec tier and with the strict reference decoder. |
| `simd_decode`              | `FuzzDecodeSIMD`         | SIMD block bodies with a valid header decode on every exec tier, each with the pivco tier of its instruction set, as the reference decoder does. |
| `stream_decode_arbitrary`  | `FuzzStreamDecode`       | Single- and multi-threaded stream decoders never panic / OOB / deadlock, agree, and `skip` matches. |
| `stream_roundtrip`         | `FuzzStreamEncode`       | Stream `Writer` / `MtWriter` round-trip across concurrency × level × block size × write method, with padding and index. |
| `index_load`               | —                        | `Index::load` and `remove_index_headers` parse arbitrary bytes safely; `append_to` → `load` round-trips. |
| `pivco_decode`             | `FuzzDecodeBlock{,Fixed}` | pivco block decode on every kernel tier: tiers agree, errors fail closed, accepted blocks are canonical. |
| `pivco_roundtrip`          | `FuzzRoundTripBlock`     | pivco encode + decode on every kernel tier with a table built from the data; tiers write identical blocks. |
| `pivco_table`              | `FuzzTable`, `FuzzLengths` | pivco `Table::set_lengths` / `build_lengths` on arbitrary lengths and histograms, round-tripping a payload. |
| `dict_parse`               | `FuzzParseDict`          | `Dict::parse` and the reference parser agree on any dictionary (ID set to its hash first), and on its ID, content, repeat, comment, phrase book entries and tables; `with_comment` keeps the ID. |
| `dict_decode`              | `FuzzDictDecode{MinLZ,SIMD}` | Blocks of types 2-5, with a fixture dictionary or one from the input: `Dict::decode` with SIMD blocks in place and after the content, and decoding after the content as stream readers do, SIMD blocks on every exec tier, all as the reference decoder. |
| `dict_roundtrip`           | `FuzzDictEncode{Content,Phrases}` | Data encoded with a dictionary at every level (a fixture dictionary with phrase book and tables, or content from the input with an optional repeat position) fits `max_encoded_len` and decodes back with `Dict::decode` and the reference decoder. |
| `dict_stream`              | `FuzzDictStreamRef`      | Streams with dictionaries, embedded and by ID, with chunks moved by edits: `Read`, `decode_concurrent` and `skip` agree, also up to an error and on a missing dictionary; decodable streams read alike from the entries of their index (`build_at`, `ReadSeeker`). A second mode round-trips through both writers with a fixture dictionary. Without a reference stream decoder, unlike Go. |

ASan's redzones around libFuzzer's exact-size input and exact-capacity
outputs stand in for the guard pages of Go's fuzzers.

## Running

```
cargo install cargo-fuzz       # one-time, needs nightly toolchain
cd crates/minlz/fuzz
cargo +nightly fuzz run decode_arbitrary -- -max_total_time=1200
MAX_SECS=1200 bash run.sh      # every target in turn
```

See [`RUNBOOK.md`](RUNBOOK.md) for triage, coverage collection, and the
`run.sh` driver that mirrors the corpus from `/mnt` to an ext4 path on
WSL.

## Seed corpora

Every target but the `dict_*` ones has a minimized seed corpus in a single
tarball hosted at <https://klauspost.com/download/rust-fuzz-corpus.tar.zst>.
Seeds for every target, derived as Go's fuzzers derive theirs (SIMD fixtures,
pivco cases, the dictionary fixtures and the reference's vectors, and Go's
seed zips when `MINLZ_TESTDATA` points at Go's `testdata`), come from the
ignored `write_fuzz_seeds` tests. See [`RUNBOOK.md` §1](RUNBOOK.md) for both.

CI (`.github/workflows/fuzz.yml`) fetches the tarball and generates the
seeds without Go's zips once per run, and shares both with the matrix jobs
via workflow artifacts. The pivco targets, `simd_decode` and `dict_decode`
also run on an arm64 runner, the only place the NEON tiers get fuzzed.
