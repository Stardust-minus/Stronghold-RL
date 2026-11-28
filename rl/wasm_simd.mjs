// tools/rl/wasm_simd.mjs — tiny zero-dependency WebAssembly SIMD128 (f32x4) kernels for plain-JS NN inference.
// Provides gemm_nt (4-token x 2-output SIMD register-tiled matrix multiply) and attention QK/PV kernels.
// Works natively in Node.js (v16+) and modern browsers; returns null cleanly if WASM SIMD128 is unavailable.

const uleb = (v) => {
  const out = [];
  do { let b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; out.push(b); } while (v);
  return out;
};
const sleb = (v) => {
  const out = [];
  let more = true;
  while (more) {
    let b = v & 0x7f; v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
  return out;
};
const str = (s) => [...uleb(s.length), ...Array.from(s, (c) => c.charCodeAt(0))];
const sec = (id, body) => [id, ...uleb(body.length), ...body];
const f32c = (v) => { const b = new ArrayBuffer(4); new Float32Array(b)[0] = v; return [0x43, ...new Uint8Array(b)]; };

// Opcodes
const I32 = 0x7f, F32 = 0x7d, V128 = 0x7b;
const BLOCK = 0x02, LOOP = 0x03, IF = 0x04, ELSE = 0x05, END = 0x0b, BR = 0x0c, BR_IF = 0x0d;
const LGET = 0x20, LSET = 0x21, LTEE = 0x22;
const I32_LOAD8_U = [0x2d, 0x00, 0x00], F32_LOAD = [0x2a, 0x02, 0x00], F32_STORE = [0x38, 0x02, 0x00];
const I32_LT_S = 0x48, I32_GE_S = 0x4e, I32_ADD = 0x6a, I32_MUL = 0x6c, I32_AND = 0x71, I32_SHL = 0x74;
const F32_GT = 0x5e, F32_ADD = 0x92, F32_MUL = 0x94;
const V128_LOAD = [0xfd, 0x00, 0x02, 0x00], V128_STORE = [0xfd, 0x0b, 0x02, 0x00];
const V128_ZERO = [0xfd, 0x0c, 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0];
const F32X4_SPLAT = [0xfd, 0x13];
const F32X4_ADD = [0xfd, 0xe4, 0x01], F32X4_MUL = [0xfd, 0xe6, 0x01];
const f32x4Extract = (lane) => [0xfd, 0x1f, lane];
const ic = (n) => [0x41, ...sleb(n)];

// Horizontal sum of v128 local `vl`, adding f32 local `biasL` (or 0 if biasL < 0), leaving f32 on stack.
function hsum(vl, biasL = -1) {
  const c = [
    LGET, vl, ...f32x4Extract(0), LGET, vl, ...f32x4Extract(1), F32_ADD,
    LGET, vl, ...f32x4Extract(2), F32_ADD, LGET, vl, ...f32x4Extract(3), F32_ADD,
  ];
  if (biasL >= 0) c.push(LGET, biasL, F32_ADD);
  return c;
}

// Store hsum(vl, biasL) with branchless optional ReLU (actL != 0 => f32.max(sum, 0)) into addr.
function storeVal(addrCode, vl, biasL, actL, tmpF) {
  return [
    ...addrCode,
    ...hsum(vl, biasL),
    LTEE, tmpF, ...f32c(0), 0x97, // f32.max(sum, 0)
    LGET, tmpF,                   // sum
    LGET, actL, 0x1b,             // select(max(sum,0), sum, act)
    ...F32_STORE,
  ];
}

function buildModuleBytes() {
  // ---- Func 0: gemm_nt(xp, wp, bp, yp, T, out, inn, act) -> void
  // Params: 0:xp, 1:wp, 2:bp (0 if no bias), 3:yp, 4:T, 5:out, 6:inn (multiple of 4), 7:act (0=none, 1=relu)
  // Locals (i32): 8:o, 9:t, 10:i, 11:innB, 12:outB, 13:r0, 14:r1, 15:x0, 16:x1, 17:x2, 18:x3, 19:y0, 20:out2, 21:T4
  // Locals (f32): 22:b0, 23:b1, 24:tmpF
  // Locals (v128): 25:v00, 26:v01, 27:v10, 28:v11, 29:v20, 30:v21, 31:v30, 32:v31, 33:w0, 34:w1, 35:xv
  const f0 = [
    3,
    14, I32,
    3, F32,
    11, V128,
    LGET, 6, ...ic(2), I32_SHL, LSET, 11,
    LGET, 5, ...ic(2), I32_SHL, LSET, 12,
    LGET, 5, ...ic(-2), I32_AND, LSET, 20,
    LGET, 4, ...ic(-4), I32_AND, LSET, 21,
    ...ic(0), LSET, 8,
    BLOCK, 0x40, LOOP, 0x40,
      LGET, 8, LGET, 20, I32_GE_S, BR_IF, 1,
      LGET, 2, IF, 0x40,
        LGET, 2, LGET, 8, ...ic(2), I32_SHL, I32_ADD, ...F32_LOAD, LSET, 22,
        LGET, 2, LGET, 8, ...ic(2), I32_SHL, I32_ADD, ...ic(4), I32_ADD, ...F32_LOAD, LSET, 23,
      ELSE,
        ...f32c(0), LSET, 22, ...f32c(0), LSET, 23,
      END,
      LGET, 1, LGET, 8, LGET, 11, I32_MUL, I32_ADD, LTEE, 13, LGET, 11, I32_ADD, LSET, 14,
      ...ic(0), LSET, 9,
      BLOCK, 0x40, LOOP, 0x40,
        LGET, 9, LGET, 21, I32_GE_S, BR_IF, 1,
        LGET, 0, LGET, 9, LGET, 11, I32_MUL, I32_ADD, LTEE, 15,
        LGET, 11, I32_ADD, LTEE, 16,
        LGET, 11, I32_ADD, LTEE, 17,
        LGET, 11, I32_ADD, LSET, 18,
        ...V128_ZERO, LSET, 25, ...V128_ZERO, LSET, 26,
        ...V128_ZERO, LSET, 27, ...V128_ZERO, LSET, 28,
        ...V128_ZERO, LSET, 29, ...V128_ZERO, LSET, 30,
        ...V128_ZERO, LSET, 31, ...V128_ZERO, LSET, 32,
        ...ic(0), LSET, 10,
        LOOP, 0x40,
          LGET, 13, LGET, 10, I32_ADD, ...V128_LOAD, LSET, 33,
          LGET, 14, LGET, 10, I32_ADD, ...V128_LOAD, LSET, 34,
          LGET, 15, LGET, 10, I32_ADD, ...V128_LOAD, LTEE, 35, LGET, 33, ...F32X4_MUL, LGET, 25, ...F32X4_ADD, LSET, 25,
          LGET, 35, LGET, 34, ...F32X4_MUL, LGET, 26, ...F32X4_ADD, LSET, 26,
          LGET, 16, LGET, 10, I32_ADD, ...V128_LOAD, LTEE, 35, LGET, 33, ...F32X4_MUL, LGET, 27, ...F32X4_ADD, LSET, 27,
          LGET, 35, LGET, 34, ...F32X4_MUL, LGET, 28, ...F32X4_ADD, LSET, 28,
          LGET, 17, LGET, 10, I32_ADD, ...V128_LOAD, LTEE, 35, LGET, 33, ...F32X4_MUL, LGET, 29, ...F32X4_ADD, LSET, 29,
          LGET, 35, LGET, 34, ...F32X4_MUL, LGET, 30, ...F32X4_ADD, LSET, 30,
          LGET, 18, LGET, 10, I32_ADD, ...V128_LOAD, LTEE, 35, LGET, 33, ...F32X4_MUL, LGET, 31, ...F32X4_ADD, LSET, 31,
          LGET, 35, LGET, 34, ...F32X4_MUL, LGET, 32, ...F32X4_ADD, LSET, 32,
          LGET, 10, ...ic(16), I32_ADD, LTEE, 10, LGET, 11, I32_LT_S, BR_IF, 0,
        END,
        LGET, 3, LGET, 9, LGET, 12, I32_MUL, I32_ADD, LGET, 8, ...ic(2), I32_SHL, I32_ADD, LSET, 19,
        ...storeVal([LGET, 19], 25, 22, 7, 24),
        ...storeVal([LGET, 19, ...ic(4), I32_ADD], 26, 23, 7, 24),
        LGET, 19, LGET, 12, I32_ADD, LSET, 19,
        ...storeVal([LGET, 19], 27, 22, 7, 24),
        ...storeVal([LGET, 19, ...ic(4), I32_ADD], 28, 23, 7, 24),
        LGET, 19, LGET, 12, I32_ADD, LSET, 19,
        ...storeVal([LGET, 19], 29, 22, 7, 24),
        ...storeVal([LGET, 19, ...ic(4), I32_ADD], 30, 23, 7, 24),
        LGET, 19, LGET, 12, I32_ADD, LSET, 19,
        ...storeVal([LGET, 19], 31, 22, 7, 24),
        ...storeVal([LGET, 19, ...ic(4), I32_ADD], 32, 23, 7, 24),
        LGET, 9, ...ic(4), I32_ADD, LSET, 9,
        BR, 0,
      END, END,
      BLOCK, 0x40, LOOP, 0x40,
        LGET, 9, LGET, 4, I32_GE_S, BR_IF, 1,
        LGET, 0, LGET, 9, LGET, 11, I32_MUL, I32_ADD, LSET, 15,
        ...V128_ZERO, LSET, 25, ...V128_ZERO, LSET, 26,
        ...ic(0), LSET, 10,
        LOOP, 0x40,
          LGET, 15, LGET, 10, I32_ADD, ...V128_LOAD, LTEE, 35,
          LGET, 13, LGET, 10, I32_ADD, ...V128_LOAD, ...F32X4_MUL, LGET, 25, ...F32X4_ADD, LSET, 25,
          LGET, 35,
          LGET, 14, LGET, 10, I32_ADD, ...V128_LOAD, ...F32X4_MUL, LGET, 26, ...F32X4_ADD, LSET, 26,
          LGET, 10, ...ic(16), I32_ADD, LTEE, 10, LGET, 11, I32_LT_S, BR_IF, 0,
        END,
        LGET, 3, LGET, 9, LGET, 12, I32_MUL, I32_ADD, LGET, 8, ...ic(2), I32_SHL, I32_ADD, LSET, 19,
        ...storeVal([LGET, 19], 25, 22, 7, 24),
        ...storeVal([LGET, 19, ...ic(4), I32_ADD], 26, 23, 7, 24),
        LGET, 9, ...ic(1), I32_ADD, LSET, 9,
        BR, 0,
      END, END,
      LGET, 8, ...ic(2), I32_ADD, LSET, 8,
      BR, 0,
    END, END,
    LGET, 20, LGET, 5, I32_LT_S,
    IF, 0x40,
      LGET, 20, LSET, 8,
      LGET, 2, IF, 0x40,
        LGET, 2, LGET, 8, ...ic(2), I32_SHL, I32_ADD, ...F32_LOAD, LSET, 22,
      ELSE, ...f32c(0), LSET, 22, END,
      LGET, 1, LGET, 8, LGET, 11, I32_MUL, I32_ADD, LSET, 13,
      ...ic(0), LSET, 9,
      BLOCK, 0x40, LOOP, 0x40,
        LGET, 9, LGET, 4, I32_GE_S, BR_IF, 1,
        LGET, 0, LGET, 9, LGET, 11, I32_MUL, I32_ADD, LSET, 15,
        ...V128_ZERO, LSET, 25,
        ...ic(0), LSET, 10,
        LOOP, 0x40,
          LGET, 15, LGET, 10, I32_ADD, ...V128_LOAD,
          LGET, 13, LGET, 10, I32_ADD, ...V128_LOAD, ...F32X4_MUL, LGET, 25, ...F32X4_ADD, LSET, 25,
          LGET, 10, ...ic(16), I32_ADD, LTEE, 10, LGET, 11, I32_LT_S, BR_IF, 0,
        END,
        LGET, 3, LGET, 9, LGET, 12, I32_MUL, I32_ADD, LGET, 8, ...ic(2), I32_SHL, I32_ADD, LSET, 19,
        ...storeVal([LGET, 19], 25, 22, 7, 24),
        LGET, 9, ...ic(1), I32_ADD, LSET, 9,
        BR, 0,
      END, END,
    END,
    END,
  ];

  // ---- Func 1: attn_qk_row(qp, kBase, kStrideB, scp, pairRowP, T, dh, sq, bh) -> f32 (max score)
  const f1 = [
    3,
    4, I32,
    2, F32,
    1, V128,
    LGET, 6, ...ic(2), I32_SHL, LSET, 11,
    ...f32c(-Infinity), LSET, 13,
    LGET, 1, LSET, 12,
    ...ic(0), LSET, 9,
    BLOCK, 0x40, LOOP, 0x40,
      LGET, 9, LGET, 5, I32_GE_S, BR_IF, 1,
      ...V128_ZERO, LSET, 15,
      ...ic(0), LSET, 10,
      LOOP, 0x40,
        LGET, 0, LGET, 10, I32_ADD, ...V128_LOAD,
        LGET, 12, LGET, 10, I32_ADD, ...V128_LOAD,
        ...F32X4_MUL, LGET, 15, ...F32X4_ADD, LSET, 15,
        LGET, 10, ...ic(16), I32_ADD, LTEE, 10, LGET, 11, I32_LT_S, BR_IF, 0,
      END,
      ...hsum(15, -1), LGET, 7, F32_MUL, LSET, 14,
      LGET, 4, IF, 0x40,
        LGET, 4, LGET, 9, I32_ADD, ...I32_LOAD8_U,
        IF, 0x40, LGET, 14, LGET, 8, F32_ADD, LSET, 14, END,
      END,
      LGET, 3, LGET, 9, ...ic(2), I32_SHL, I32_ADD, LGET, 14, ...F32_STORE,
      LGET, 14, LGET, 13, F32_GT, IF, 0x40, LGET, 14, LSET, 13, END,
      LGET, 12, LGET, 2, I32_ADD, LSET, 12,
      LGET, 9, ...ic(1), I32_ADD, LSET, 9,
      BR, 0,
    END, END,
    LGET, 13,
    END,
  ];

  // ---- Func 2: attn_pv_row(vBase, vStrideB, scp, yp, T, dh) -> void
  const f2 = [
    2,
    4, I32,
    1, V128,
    LGET, 5, ...ic(2), I32_SHL, LSET, 8,
    ...ic(0), LSET, 7,
    LOOP, 0x40,
      LGET, 3, LGET, 7, I32_ADD, ...V128_ZERO, ...V128_STORE,
      LGET, 7, ...ic(16), I32_ADD, LTEE, 7, LGET, 8, I32_LT_S, BR_IF, 0,
    END,
    LGET, 0, LSET, 9,
    ...ic(0), LSET, 6,
    BLOCK, 0x40, LOOP, 0x40,
      LGET, 6, LGET, 4, I32_GE_S, BR_IF, 1,
      LGET, 2, LGET, 6, ...ic(2), I32_SHL, I32_ADD, ...F32_LOAD, ...F32X4_SPLAT, LSET, 10,
      ...ic(0), LSET, 7,
      LOOP, 0x40,
        LGET, 3, LGET, 7, I32_ADD,
        LGET, 3, LGET, 7, I32_ADD, ...V128_LOAD,
        LGET, 9, LGET, 7, I32_ADD, ...V128_LOAD,
        LGET, 10, ...F32X4_MUL, ...F32X4_ADD,
        ...V128_STORE,
        LGET, 7, ...ic(16), I32_ADD, LTEE, 7, LGET, 8, I32_LT_S, BR_IF, 0,
      END,
      LGET, 9, LGET, 1, I32_ADD, LSET, 9,
      LGET, 6, ...ic(1), I32_ADD, LSET, 6,
      BR, 0,
    END, END,
    END,
  ];

  const t0 = [0x60, 8, I32, I32, I32, I32, I32, I32, I32, I32, 0];
  const t1 = [0x60, 9, I32, I32, I32, I32, I32, I32, I32, F32, F32, 1, F32];
  const t2 = [0x60, 6, I32, I32, I32, I32, I32, I32, 0];
  const typeSec = sec(1, [3, ...t0, ...t1, ...t2]);
  const impSec = sec(2, [1, ...str('env'), ...str('mem'), 0x02, 0x00, ...uleb(1)]);
  const funcSec = sec(3, [3, 0, 1, 2]);
  const expSec = sec(7, [
    3,
    ...str('gemm_nt'), 0x00, 0,
    ...str('attn_qk_row'), 0x00, 1,
    ...str('attn_pv_row'), 0x00, 2,
  ]);
  const codeSec = sec(10, [
    3,
    ...uleb(f0.length), ...f0,
    ...uleb(f1.length), ...f1,
    ...uleb(f2.length), ...f2,
  ]);
  return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...typeSec, ...impSec, ...funcSec, ...expSec, ...codeSec]);
}

let cachedMod = undefined;
function getModule() {
  if (cachedMod !== undefined) return cachedMod;
  try { cachedMod = new WebAssembly.Module(buildModuleBytes()); } catch { cachedMod = null; }
  return cachedMod;
}

export function createSimdArena(initialBytes = 4 * 1024 * 1024) {
  const mod = getModule();
  if (!mod) return null;
  const pages = Math.max(1, Math.ceil(initialBytes / 65536));
  const mem = new WebAssembly.Memory({ initial: pages });
  const inst = new WebAssembly.Instance(mod, { env: { mem } });
  let off = 16; // reserve 0 as null pointer
  const ensure = (need) => {
    const cur = mem.buffer.byteLength;
    if (need <= cur) return;
    mem.grow(Math.ceil((need - cur) / 65536));
  };
  const allocBytes = (bytes) => {
    const p = (off + 15) & ~15;
    ensure(p + bytes);
    off = p + bytes;
    return p;
  };
  return {
    mem,
    gemm_nt: inst.exports.gemm_nt,
    attn_qk_row: inst.exports.attn_qk_row,
    attn_pv_row: inst.exports.attn_pv_row,
    allocBytes,
    copyF32(src) {
      const p = allocBytes(src.length * 4);
      new Float32Array(mem.buffer, p, src.length).set(src);
      return p;
    },
    f32(ptr, len) { return new Float32Array(mem.buffer, ptr, len); },
    u8(ptr, len) { return new Uint8Array(mem.buffer, ptr, len); },
  };
}
