// Runs a wasm32-wasip1 program, such as mz.wasm or cross_codec.wasm, under Node's WASI, with DIR
// as /d:
//   node --no-liftoff run_wasi.mjs PROGRAM.wasm DIR [args...]
import { readFile } from 'node:fs/promises';
import { basename } from 'node:path';
import { WASI } from 'node:wasi';

const [wasmPath, dir, ...args] = process.argv.slice(2);
const wasi = new WASI({ version: 'preview1', args: [basename(wasmPath, '.wasm'), ...args], preopens: { '/d': dir }, returnOnExit: true });
const inst = await WebAssembly.instantiate(await WebAssembly.compile(await readFile(wasmPath)), wasi.getImportObject());
process.exitCode = wasi.start(inst);
