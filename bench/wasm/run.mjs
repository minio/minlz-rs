// Benchmarks and differentially checks MinLZ SIMD blocks in V8 over WebAssembly.
//
// Usage:
//   node bench/wasm/run.mjs                 measure, prints METRIC lines
//   node bench/wasm/run.mjs --verify        run the wasm self-check, exit 1 on failure
//   node bench/wasm/run.mjs --golden write  write bench/wasm/golden.json (hashes only)
//   node bench/wasm/run.mjs --golden check  compare encodings against golden.json
//
// The corpus is a directory of `*.blocks` files, each a run of big-endian u32 length followed by
// that many bytes. Default /tmp/s3-codec; override with MINLZ_WASM_CORPUS. Only hashes are
// written to the repository.

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const wasmPath = path.join(here, 'target/wasm32-unknown-unknown/release/minlz_wasm_bench.wasm');
const goldenPath = path.join(here, 'golden.json');
const corpusDir = process.env.MINLZ_WASM_CORPUS || '/tmp/s3-codec';

const CALIB_ITERS = 5_000_000;
const calibRefPath = path.join(here, 'calib.json');
// Frozen standalone wasm module containing `mlz_calib(u32) -> u64`. Keeping it in its own
// WebAssembly.Module prevents code-layout shifts in minlz_wasm_bench.wasm from changing
// calibration speed across builds.
const CALIB_WASM_B64 =
  'AGFzbQEAAAABBgFgAX8BfgMCAQAFAwEAEAcWAgZtZW1vcnkCAAltbHpfY2FsaWIAAAqCAwH/AgMBfgF8BX4CQCAADQBC69isg4jPleItDwsCQAJAAkAgAEEBRw0AQvC989WJz5WaEiEBRJvy1xoAAPA/IQJCACEDDAELIACtIgFCAYMhBCABQv7///8PgyEFQvC989WJz5WaEiEBRJvy1xoAAPA/IQJCACEDQgAhBgNAIAJEON8GAAAA8D+iIAMiAyABQg2GIAGFIgFCB4ggAYUiAUIRhiABhSIBQp26s/uUkv2iJX58Ige6RKxD0tFdcjI8oqBEON8GAAAA8D+iIAMgBiABQoDAjt3ZvYrJvn9+fCAHhSIBQgeIIAGFIgFCEYYgAYVCnbqz+5SS/aIlfiIHfEIBfCIBukSsQ9LRXXIyPKKgIQIgBkKAgAF8IQYgBSADQgJ8IgNSDQALIAcgA3xCf3whASAEUA0BCyACRDjfBgAAAPA/oiABQg2GIAGFIgFCB4ggAYUiAUIRhiABhUKdurP7lJL9oiV+IAN8IgG6RKxD0tFdcjI8oqAhAgsgASACvYUL';
const calibFn = new WebAssembly.Instance(
  new WebAssembly.Module(Buffer.from(CALIB_WASM_B64, 'base64')),
  {},
).exports.mlz_calib;

const ERR = {
  1: 'encode failed',
  2: 'decoded_len failed',
  3: 'decode failed',
  4: 'cold decoded_len failed',
  5: 'cold decode failed',
};

function die(msg) {
  console.error(`ERROR: ${msg}`);
  process.exit(1);
}

const phases = {load: 0, copy: 0, encode: 0, decode: 0, cold: 0, verify: 0};

function instantiate() {
  const bytes = fs.readFileSync(wasmPath);
  const start = performance.now();
  const mod = new WebAssembly.Module(bytes);
  const inst = new WebAssembly.Instance(mod, {});
  phases.load = performance.now() - start;
  return {bytes: bytes.length, e: inst.exports, mem: inst.exports.memory};
}

function parseCorpus() {
  const names = fs
    .readdirSync(corpusDir)
    .filter((f) => f.endsWith('.blocks'))
    .sort();
  if (names.length === 0) die(`no *.blocks in ${corpusDir}`);
  const files = [];
  let total = 0;
  for (const name of names) {
    const buf = fs.readFileSync(path.join(corpusDir, name));
    const blocks = [];
    let p = 0;
    while (p < buf.length) {
      if (p + 4 > buf.length) die(`${name}: truncated length at ${p}`);
      const len = buf.readUInt32BE(p);
      p += 4;
      if (p + len > buf.length) die(`${name}: block overruns at ${p}`);
      blocks.push({off: p, len});
      p += len;
    }
    files.push({name, buf, blocks, bytes: blocks.reduce((a, b) => a + b.len, 0)});
    total += blocks.length;
  }
  return {files, total};
}

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

const mbps = (bytes, ms) => bytes / 1e6 / (ms / 1e3);

function main() {
  const args = process.argv.slice(2);
  const verify = args.includes('--verify');
  const goldenAt = args.indexOf('--golden');
  const goldenMode = goldenAt >= 0 ? args[goldenAt + 1] : null;

  if (!fs.existsSync(wasmPath)) die(`missing ${wasmPath}; run cargo build first`);
  const {bytes: wasmBytes, e, mem} = instantiate();

  const {files, total} = parseCorpus();

  // One source buffer for the whole corpus, filled straight through the module's memory.
  let start = performance.now();
  // The buffer holds whole files, length prefixes included; the metrics count block bytes.
  const bufBytes = files.reduce((a, f) => a + f.buf.length, 0);
  const srcBytes = files.reduce((a, f) => a + f.bytes, 0);
  const desc = new Uint32Array(2 * total);
  let di = 0;
  let at = 0;
  for (const f of files) {
    f.srcBase = at;
    f.first = di / 2;
    for (const b of f.blocks) {
      desc[di++] = b.off + at;
      desc[di++] = b.len;
    }
    at += f.buf.length;
  }
  const srcPtr = e.mlz_src_reserve(bufBytes);
  const dptr = e.mlz_alloc(desc.byteLength);
  const view = new Uint8Array(mem.buffer, srcPtr, bufBytes);
  for (const f of files) view.set(f.buf, f.srcBase);
  new Uint8Array(mem.buffer, dptr, desc.byteLength).set(new Uint8Array(desc.buffer));
  e.mlz_src_commit(bufBytes);
  e.mlz_set_desc(dptr, total);
  phases.copy = performance.now() - start;

  if (verify) {
    const vstart = performance.now();
    const r = e.mlz_selftest();
    phases.verify = performance.now() - vstart;
    const ok = r === 0;
    console.log(`selftest ${ok ? 'ok' : 'FAILED'} code=0x${(r >>> 0).toString(16)} in ${phases.verify.toFixed(0)} ms`);
    if (!ok) process.exit(1);
  }

  // Per-file block ranges in the descriptor order (the files, in sorted order).
  let first = 0;
  for (const f of files) {
    f.first = first;
    first += f.blocks.length;
  }
  const indexOf = () => new Uint32Array(mem.buffer, e.mlz_index_ptr(), 2 * total);

  const checkError = (code, phase) => {
    const err = e.mlz_error();
    if (err !== 0) die(`${ERR[err] || `error ${err}`} in ${phase} (returned ${code})`);
  };

  if (verify && !goldenMode) {
    // The self-check is the whole task.
    console.error(`phases ms: load ${phases.load.toFixed(0)} copy ${phases.copy.toFixed(0)} verify ${phases.verify.toFixed(0)}`);
    return;
  }

  function encodeAt(level, reps) {
    const times = [];
    let ret = 0;
    let index = null;
    for (let r = 0; r < reps; r++) {
      const s = performance.now();
      ret = e.mlz_encode(level, 1);
      times.push(performance.now() - s);
      index = indexOf();
    }
    checkError(ret, `encode level ${level}`);
    for (const f of files) {
      let enc = 0;
      for (let i = 0; i < f.blocks.length; i++) enc += index[2 * (f.first + i) + 1];
      f.enc = enc;
    }
    return times;
  }

  function decodeWarm(reps) {
    const times = [];
    for (let r = 0; r < reps; r++) {
      const s = performance.now();
      const ret = e.mlz_decode(1);
      times.push(performance.now() - s);
      checkError(ret, 'decode');
    }
    return times;
  }

  function decodeCold(mode, passes) {
    const times = [];
    for (let p = 0; p < passes; p++) {
      const s = performance.now();
      const ret = e.mlz_decode_cold(mode);
      times.push(performance.now() - s);
      checkError(ret, `cold decode mode ${mode}`);
    }
    return times;
  }

  // Paired A/B: the same pass with the SIMD128 tier on and off, back to back, so a change in the
  // machine's speed between runs cannot make a tier look better or worse. On a build without the
  // tier both sides run the same kernels, which makes the ratio 1. Each rep also brackets the ON
  // pass with two halves of a fixed calibration loop so `decode_cal`/`encode_cal` track the exact
  // CPU frequency during each rep rather than a single sample taken seconds earlier.
  const WASM_BITS = 64 | 128;
  const PAIR_CALIB_HALF = 500_000;
  function pair(fn, reps) {
    const on = [];
    const off = [];
    const cal = [];
    for (let r = 0; r < reps; r++) {
      e.mlz_disable(0);
      let ts = performance.now();
      calibFn(PAIR_CALIB_HALF);
      const ca = performance.now() - ts;
      ts = performance.now();
      fn();
      on.push(performance.now() - ts);
      checkError(0, 'paired on');
      ts = performance.now();
      calibFn(PAIR_CALIB_HALF);
      const cb = performance.now() - ts;
      // Use the faster half of the bracket so a one-sided OS preemption during
      // mlz_calib cannot lower calOps and fake a decode_cal/encode_cal speedup.
      cal.push(2 * Math.min(ca, cb));
      e.mlz_disable(WASM_BITS);
      ts = performance.now();
      fn();
      off.push(performance.now() - ts);
      checkError(0, 'paired off');
      e.mlz_disable(0);
    }
    const calOps = cal.map((c) => (2 * PAIR_CALIB_HALF) / c);
    return {
      on: median(on),
      off: median(off),
      ratio: median(on.map((v, i) => off[i] / v)),
      // Normalized ms at 1 op/ms; divide by calibRef to get normalized ms at reference speed.
      onPerCalOp: median(on.map((v, i) => v * calOps[i])),
      calOps: median(calOps),
    };
  }
  const ratioGeomean = (rs) => Math.exp(rs.reduce((a, r) => a + Math.log(r), 0) / rs.length);

  function calib() {
    calibFn(CALIB_ITERS); // warm up TurboFan tier-up before timing
    const ts = [];
    for (let i = 0; i < 5; i++) {
      const s = performance.now();
      calibFn(CALIB_ITERS);
      ts.push(performance.now() - s);
    }
    return median(ts);
  }

  if (goldenMode) {
    const hashes = {};
    for (const level of [4, 5, 6, 261]) {
      encodeAt(level, 1);
      const store = new Uint8Array(mem.buffer, e.mlz_store_ptr(), e.mlz_totals(0));
      const index = indexOf();
      for (const f of files) {
        const h = crypto.createHash('sha256');
        for (let i = 0; i < f.blocks.length; i++) {
          const off = index[2 * (f.first + i)];
          const len = index[2 * (f.first + i) + 1];
          h.update(store.subarray(off, off + len));
        }
        hashes[`${f.name}/${level}`] = h.digest('hex');
      }
    }
    if (goldenMode === 'write') {
      fs.writeFileSync(goldenPath, JSON.stringify(hashes, null, 1) + '\n');
      console.log(`wrote ${goldenPath} (${Object.keys(hashes).length} hashes)`);
      return;
    }
    if (!fs.existsSync(goldenPath)) die(`missing ${goldenPath}`);
    const want = JSON.parse(fs.readFileSync(goldenPath, 'utf8'));
    let bad = 0;
    for (const [k, v] of Object.entries(want)) {
      if (hashes[k] !== v) {
        console.error(`golden mismatch: ${k}: ${hashes[k]} != ${v}`);
        bad++;
      }
    }
    console.log(`golden ${bad === 0 ? 'ok' : 'MISMATCH'} (${Object.keys(want).length} entries)`);
    if (bad !== 0) process.exit(1);
    return;
  }

  // One stored pass, then a full warm-up round so V8 has tiered the kernels up before any
  // measurement (the first round of a fresh process is otherwise ~2% slow and dominates a
  // single-run comparison).
  encodeAt(5, 1);
  e.mlz_encode_range(5, 0, files[0].blocks.length, 2);
  e.mlz_decode_range(0, files[0].blocks.length, 2);
  e.mlz_encode(5, 2);
  e.mlz_decode(2);
  start = performance.now();
  const calibMs = calib();
  for (const f of files) {
    f.encPair = pair(() => {
      if (e.mlz_encode_range(5, f.first, f.blocks.length, 1) === 0 && e.mlz_error() !== 0) die('encode failed');
    }, 5);
    f.decPair = pair(() => {
      if (e.mlz_decode_range(f.first, f.blocks.length, 1) === 0 && e.mlz_error() !== 0) die('decode failed');
    }, 11);
  }
  phases.encode = performance.now() - start;

  // Whole-corpus passes for the absolute numbers and the cold phases.
  start = performance.now();
  const encTimes = encodeAt(5, 3);
  const encBalTimes = encodeAt(6, 3);
  phases.encode += performance.now() - start;

  start = performance.now();
  const decTimes = decodeWarm(7);
  encodeAt(6, 1);
  const decBalTimes = decodeWarm(5);
  encodeAt(5, 1);
  phases.decode = performance.now() - start;

  start = performance.now();
  const coldFresh = decodeCold(0, 3);
  const coldClear = decodeCold(1, 3);
  phases.cold = performance.now() - start;

  const decMs = median(decTimes);
  const encMs = median(encTimes);
  const srcMB = srcBytes / 1e6;
  const encBytes = files.reduce((a, f) => a + f.enc, 0);

  // Classic (non-SIMD) Fastest blocks on the same corpus, as monitors: the other block format,
  // with no entropy layer. Decoded into the same pinned buffer, then the SIMD-block store is
  // restored so nothing after this sees classic sizes.
  start = performance.now();
  const encClassicTimes = encodeAt(1, 3);
  const decClassicTimes = decodeWarm(7);
  encodeAt(5, 1);
  phases.classic = performance.now() - start;
  const calibOps = CALIB_ITERS / calibMs;
  const calibRef = fs.existsSync(calibRefPath) ? JSON.parse(fs.readFileSync(calibRefPath, 'utf8')).ops_per_ms : calibOps;

  const geo = (pick) => Math.exp(files.reduce((a, f) => a + Math.log(pick(f)), 0) / files.length);
  const decAbs = geo((f) => mbps(f.bytes, f.decPair.on));
  const encAbs = geo((f) => mbps(f.bytes, f.encPair.on));
  const decCal = geo((f) => mbps(f.bytes, f.decPair.onPerCalOp / calibRef));
  const encCal = geo((f) => mbps(f.bytes, f.encPair.onPerCalOp / calibRef));
  const decGen = geo((f) => mbps(f.bytes, f.decPair.off));
  const encGen = geo((f) => mbps(f.bytes, f.encPair.off));
  const decX = ratioGeomean(files.map((f) => f.decPair.ratio));
  const encX = ratioGeomean(files.map((f) => f.encPair.ratio));

  const out = [];
  const put = (k, v, digits = 4) => out.push(`METRIC ${k}=${typeof v === 'number' ? v.toFixed(digits) : v}`);

  // Objectives: paired tier ratios (machine-speed independent), and calibration-normalized
  // absolute throughput (so a win in shared code still counts).
  put('decode_x', decX);
  put('encode_x', encX);
  put('decode_cal', decCal, 1);
  put('encode_cal', encCal, 1);
  // Monitors.
  put('decode_mb_s', decAbs, 1);
  put('encode_mb_s', encAbs, 1);
  put('decode_generic_mb_s', decGen, 1);
  put('encode_generic_mb_s', encGen, 1);
  put('decode_all_mb_s', mbps(srcBytes, decMs), 1);
  put('encode_all_mb_s', mbps(srcBytes, encMs), 1);
  put('decode_balanced_mb_s', mbps(srcBytes, median(decBalTimes)), 1);
  put('encode_balanced_mb_s', mbps(srcBytes, median(encBalTimes)), 1);
  put('decode_cold_fresh_mb_s', mbps(srcBytes, median(coldFresh)), 1);
  put('decode_cold_clear_mb_s', mbps(srcBytes, median(coldClear)), 1);
  put('encode_classic_mb_s', mbps(srcBytes, median(encClassicTimes)), 1);
  put('decode_classic_mb_s', mbps(srcBytes, median(decClassicTimes)), 1);
  put('size_ratio', encBytes / srcBytes, 5);
  put('wasm_kb', wasmBytes / 1024, 1);
  put('calib_ops_per_ms', calibOps, 1);
  put('corpus_mb', srcMB, 1);
  put('blocks', total, 0);
  for (const f of files) {
    const tag = f.name.replace('.blocks', '').replace(/[^a-z0-9]/gi, '');
    put(`decode_${tag}_mb_s`, mbps(f.bytes, f.decPair.on), 1);
    put(`encode_${tag}_mb_s`, mbps(f.bytes, f.encPair.on), 1);
  }

  console.log(out.join('\n'));
  console.error(
    `phases ms: load ${phases.load.toFixed(0)} copy ${phases.copy.toFixed(0)} ` +
      `encode ${phases.encode.toFixed(0)} decode ${phases.decode.toFixed(0)} ` +
      `cold ${phases.cold.toFixed(0)} classic ${phases.classic.toFixed(0)} calib ${calibMs.toFixed(1)}ms` +
      (verify ? ` verify ${phases.verify.toFixed(0)}` : '') +
      `  (decode p50 ${decMs.toFixed(1)} ms over ${decTimes.length} passes)`,
  );
}

main();
