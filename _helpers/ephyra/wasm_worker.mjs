import fs from 'node:fs';

const wasmPath = process.argv[2];
const wasmBytes = fs.readFileSync(wasmPath);
const wasmMod = new WebAssembly.Module(wasmBytes);

let inst, mem, exp;
function init() {
  inst = new WebAssembly.Instance(wasmMod, {});
  exp = inst.exports;
  mem = () => new Uint8Array(exp.memory.buffer);
}
init();

// Simple binary framing over stdin/stdout:
// Request:  [u8 op][u32 arg1][u32 arg2][u32 payload_len][payload...]
//   op=1: encode(len=payload_len, level=arg1) -> [i32 rc][u32 out_len][out]
//   op=2: decode(len=payload_len)             -> [i32 rc][u32 out_len][out]
//   op=3: cpu_force(mask=arg1)                -> [i32 0][u32 0]
//   op=4: pivco_encode(len=payload_len)       -> [i32 rc][u32 out_len][256 lens + out]
//   op=5: pivco_decode(dst_len=arg1, payload = 256 lens + src) -> [i32 rc][u32 out_len][out]
//   op=6: reset instance                      -> [i32 0][u32 0]
// On WASM trap: re-init instance and reply [i32 -999][u32 msg_len][utf8 msg]

let buf = Buffer.alloc(0);

function writeReply(rc, data) {
  const hdr = Buffer.allocUnsafe(8);
  hdr.writeInt32LE(rc, 0);
  hdr.writeUInt32LE(data.length, 4);
  process.stdout.write(hdr);
  if (data.length > 0) process.stdout.write(data);
}

function handle(op, arg1, arg2, payload) {
  try {
    if (op === 6) {
      init();
      writeReply(0, Buffer.alloc(0));
      return;
    }
    if (op === 3) {
      exp.wasm_cpu_force(arg1);
      writeReply(0, Buffer.alloc(0));
      return;
    }
    const cap = exp.buf_cap();
    if (op === 1) {
      if (payload.length > cap) { writeReply(-100, Buffer.alloc(0)); return; }
      const sp = exp.src_ptr();
      mem().set(payload, sp);
      const rc = exp.wasm_encode(payload.length, arg1);
      if (rc >= 0) {
        const dp = exp.dst_ptr();
        writeReply(rc, Buffer.from(mem().subarray(dp, dp + rc)));
      } else {
        writeReply(rc, Buffer.alloc(0));
      }
      return;
    }
    if (op === 2) {
      if (payload.length > cap) { writeReply(-100, Buffer.alloc(0)); return; }
      const sp = exp.src_ptr();
      mem().set(payload, sp);
      const rc = exp.wasm_decode(payload.length);
      if (rc >= 0) {
        const dp = exp.dst_ptr();
        writeReply(rc, Buffer.from(mem().subarray(dp, dp + rc)));
      } else {
        writeReply(rc, Buffer.alloc(0));
      }
      return;
    }
    if (op === 4) {
      if (payload.length > cap) { writeReply(-100, Buffer.alloc(0)); return; }
      const sp = exp.src_ptr();
      mem().set(payload, sp);
      const rc = exp.wasm_pivco_encode(payload.length);
      if (rc >= 0) {
        const lp = exp.lens_ptr();
        const dp = exp.dst_ptr();
        const m = mem();
        const out = Buffer.concat([Buffer.from(m.subarray(lp, lp + 256)), Buffer.from(m.subarray(dp, dp + rc))]);
        writeReply(rc, out);
      } else {
        writeReply(rc, Buffer.alloc(0));
      }
      return;
    }
    if (op === 5) {
      const srcLen = payload.length - 256;
      if (srcLen < 0 || srcLen > cap) { writeReply(-100, Buffer.alloc(0)); return; }
      const lp = exp.lens_ptr();
      const sp = exp.src_ptr();
      const m = mem();
      m.set(payload.subarray(0, 256), lp);
      m.set(payload.subarray(256), sp);
      const rc = exp.wasm_pivco_decode(srcLen, arg1);
      if (rc >= 0) {
        const dp = exp.dst_ptr();
        writeReply(rc, Buffer.from(mem().subarray(dp, dp + rc)));
      } else {
        writeReply(rc, Buffer.alloc(0));
      }
      return;
    }
    writeReply(-101, Buffer.alloc(0));
  } catch (e) {
    const msg = Buffer.from(String(e && e.stack ? e.stack : e), 'utf8');
    init();
    writeReply(-999, msg);
  }
}

process.stdin.on('data', (chunk) => {
  buf = buf.length === 0 ? chunk : Buffer.concat([buf, chunk]);
  while (buf.length >= 13) {
    const op = buf[0];
    const arg1 = buf.readUInt32LE(1);
    const arg2 = buf.readUInt32LE(5);
    const plen = buf.readUInt32LE(9);
    if (buf.length < 13 + plen) break;
    const payload = buf.subarray(13, 13 + plen);
    buf = buf.subarray(13 + plen);
    handle(op, arg1, arg2, payload);
  }
});
