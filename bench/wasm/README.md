# bench/wasm

Drives the block codec from WebAssembly to measure it under V8 (Node, and the
same runtime Cloudflare Workers use), and to differentially check it on wasm32.

## Build and run

```sh
RUSTFLAGS='-C target-feature=+simd128' \
  cargo build --release --manifest-path bench/wasm/Cargo.toml \
  --target wasm32-unknown-unknown
bash bench/wasm/optimize.sh          # optional: wasm-opt -O3 on the built module
node --expose-gc bench/wasm/run.mjs           # measure, prints METRIC lines
node --expose-gc bench/wasm/run.mjs --verify  # differential self-check
node --expose-gc bench/wasm/run.mjs --golden check
```

A build without `+simd128` runs the portable kernels and reports the same
metrics with the tier ratio at 1.

The corpus is a directory of `*.blocks` files, each a run of big-endian `u32`
length followed by that many bytes, at `$MINLZ_WASM_CORPUS` (default
`/tmp/s3-codec`). The corpus is never written out. `golden.json` holds SHA-256
hashes of the encodings of that corpus at each level (`--golden write`
regenerates it), so an encoder change cannot pass by changing the bytes.

## What is measured

- `decode_mb_s`, `encode_mb_s`: throughput of FastestSimd blocks, with the
  wasm32 SIMD128 tier. `decode_x` and `encode_x` are the ratios of the same
  pass with the tier on versus off (paired back to back, so a change in the
  machine's speed cannot favour either side), and `decode_cal`/`encode_cal`
  the on throughput normalized by a fixed calibration loop (`calib.json`).
- Per-file numbers for the geometric means, the BalancedSimd levels, classic
  blocks for comparison, and cold decodes into a fresh (or cleared) `Vec`.
- `wasm_kb`, the size of the built module, and `size_ratio`.

The phases are timed apart: copy the source into linear memory, encode, warm
decode into a pinned buffer (no allocation or zero fill), cold decode
(shuffled), the whole-corpus pass, and the classic-block pass.

`--verify` runs `mlz_selftest`: every level against the clean-room reference
decoder and against both CPU tiers, truncated and corrupted input,
incompressible data, short and overlapping matches, and exact-size buffers.
