#!/usr/bin/env bash
# Post-processes the built benchmark module with Binaryen's wasm-opt -O3, in place.
# V8 runs the optimized module ~4% faster decoding and ~2% faster encoding, and the module is
# ~12% smaller (368 KB -> 324 KB). The selftest and golden hashes still check the result.
# Falls back to npx when wasm-opt is not installed; set WASM_OPT=none to skip.
set -euo pipefail
cd "$(dirname "$0")/../.."
W=bench/wasm/target/wasm32-unknown-unknown/release/minlz_wasm_bench.wasm
if [ "${WASM_OPT:-}" = none ]; then exit 0; fi
if [ -z "${WASM_OPT:-}" ]; then
  if command -v wasm-opt >/dev/null 2>&1; then WASM_OPT=wasm-opt; else WASM_OPT="npx -y wasm-opt@2.0.1"; fi
fi
$WASM_OPT --enable-simd --enable-bulk-memory --enable-sign-ext \
  --enable-nontrapping-float-to-int --enable-mutable-globals \
  -O3 -g "$W" -o "$W.opt"
mv "$W.opt" "$W"
