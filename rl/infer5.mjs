// tools/rl/infer5.mjs — (A1, 11-13, arch) plain-JS / WASM-SIMD128 forward of model5.SPNet5 (export5.py manifest + bin).
// Exact rewrite of the torch forward up to float rounding:
//  - every id field's embedding is folded into a per-code table of its row encoder's first layer (the bond identity
//    embedding into a per-row bias), as infer2.mjs does;
//  - absent tokens are skipped; unit <-> bond attention bias (beta per head); GELU-tanh; LayerNorm eps 1e-5; QK-LayerNorm;
//  - (P2 11-16) joint picker head (manifest joint 1 | 2) with ref = lastRef { pool, toks };
//  - preallocated contiguous scratch buffers, 4x2 WASM SIMD128 GEMM + attention (JS 4x2 fallback), and candidate-invariant
//    block caching (prepareBase / forwardPatched) for multi-candidate layout scoring.
import { readFileSync } from 'node:fs';
import { createSimdArena } from './wasm_simd.mjs';

const C0 = Math.sqrt(2 / Math.PI);
const gelu = (x) => 0.5 * x * (1 + Math.tanh(C0 * (x + 0.044715 * x * x * x)));

export class SPPolicy5 {
  constructor(m, f32) {
    this.m = m; this.D = m.D; this.A = m.A;
    const cfg = m.cfg; this.d = cfg.d; this.H = cfg.heads; this.dh = cfg.d / cfg.heads; this.ffn = cfg.ffn;
    const W = (name) => { const t = m.tensors[name]; if (!t) throw new Error(`missing tensor ${name}`); return { data: f32.subarray(t.offset, t.offset + t.shape.reduce((x, y) => x * y, 1)), shape: t.shape }; };
    const lin = (p, bias = true) => { const w = W(`${p}.weight`); return { w: w.data, b: bias ? W(`${p}.bias`).data : null, out: w.shape[0], inn: w.shape[1] }; };
    const ln = (p) => ({ w: W(`${p}.weight`).data, b: W(`${p}.bias`).data, n: W(`${p}.weight`).shape[0] });
    this.W = W; this.lin = lin;
    const fold = (l0, parts, embPrefix) => {
      let col = 0; const segs = [];
      for (const L of parts) {
        segs.push({ L, kind: 'num', col, num: Int32Array.from(L.numeric) }); col += L.numeric.length;
        for (const [field, voc] of L.ids) {
          const E = W(`${embPrefix}${voc}.weight`), dim = m.emb[voc], n = E.shape[0], T = new Float32Array(n * l0.out);
          for (let code = 0; code < n; code++) for (let o = 0; o < l0.out; o++) {
            let s = 0; const row = o * l0.inn + col;
            for (let k = 0; k < dim; k++) s += l0.w[row + k] * E.data[code * dim + k];
            T[code * l0.out + o] = s;
          }
          segs.push({ L, kind: 'id', field, n, T, col }); col += dim;
        }
      }
      return { segs, col };
    };
    this.typ = W('tower.typ').data;
    this.blocks = [];
    const bondId = W('tower.bond_id');
    m.tok.forEach((name, j) => {
      const L = m.layout[name], parts = [L, ...(m.merge[name] || []).map((x) => m.layout[x])];
      const l0 = lin(`tower.rowenc.${name}.0`), l2 = lin(`tower.rowenc.${name}.2`);
      const { segs, col } = fold(l0, parts, 'tower.emb.');
      let rowBias = null;
      if (name === 'bonds') {
        const be = bondId.shape[1]; rowBias = new Float32Array(L.count * l0.out);
        for (let r = 0; r < L.count; r++) for (let o = 0; o < l0.out; o++) {
          let s = 0; for (let k = 0; k < be; k++) s += l0.w[o * l0.inn + col + k] * bondId.data[r * be + k];
          rowBias[r * l0.out + o] = s;
        }
      }
      const pf = m.pieceField[name], planM = name === 'plan' && !!m.tensors['tower.memb.plan.weight'];
      this.blocks.push({ name, j, L, parts, l0, l2, segs, rowBias, pf: pf === undefined ? -1 : pf, planM,
        memb: pf === undefined && !planM ? null : lin(`tower.memb.${name}`, false) });
    });
    const gL = [m.layout.global, ...(m.gmerge || []).map((x) => m.layout[x])];
    this.gParts = gL;
    this.g0 = lin('tower.genc.0'); this.g2 = lin('tower.genc.2'); this.gfold = fold(this.g0, gL, 'tower.emb.');
    this.layers = [];
    for (let i = 0; i < cfg.layers; i++) {
      const p = `tower.layers.${i}`;
      this.layers.push({ ln1: ln(`${p}.ln1`), qkv: lin(`${p}.qkv`), o: lin(`${p}.o`), ln2: ln(`${p}.ln2`), f1: lin(`${p}.f1`), f2: lin(`${p}.f2`),
        qn: cfg.qkn ? ln(`${p}.qn`) : null, kn: cfg.qkn ? ln(`${p}.kn`) : null });
    }
    this.lnf = ln('tower.lnf');
    this.beta = m.memberBias ? W('tower.beta').data : null;
    this.member = new Map();
    for (const [k, v] of Object.entries(m.member)) {
      this.member.set(Number(k), (v || []).filter((b) => b >= 0 && b < m.NB));
    }
    this.t0 = lin('trunk.0'); this.t2 = lin('trunk.2'); this.sc = lin('scalar');
    this.ptr = {};
    this._ptrBuf = {};
    for (const n of m.pointer) {
      const p0 = lin(`ptr.${n}.0`), p2 = lin(`ptr.${n}.2`);
      this.ptr[n] = { p0, p2 };
      this._ptrBuf[n] = { cc: new Float32Array(p0.out), hid: new Float32Array(p0.out) };
    }
    if (m.band) {
      this.b0 = lin('band_enc.0'); this.b2 = lin('band_enc.2'); this.bfold = fold(this.b0, [m.band], 'band_emb.');
      this._bh0 = new Float32Array(this.b0.out); this._bh = new Float32Array(this.b2.out);
    }
    this.logits = new Float32Array(this.A);
    this.lastRef = null;
    const maxL0 = Math.max(this.g0.out, ...this.blocks.map((b) => b.l0.out));
    this._h0 = new Float32Array(maxL0);
    this._cat = new Float32Array(3 * this.d);
    this._hin = m.joint ? new Float32Array(6 * this.d) : null;
    this._t0 = new Float32Array(this.t0.out);
    this._c = new Float32Array(this.t2.out);
    this._span = {};
    let maxToks = 1;
    for (const B of this.blocks) { this._span[B.name] = new Int32Array(B.L.count); maxToks += B.L.count; }
    this._simd = (this.d & 3) === 0 ? createSimdArena(2 * 1024 * 1024) : null;
    if (this._simd) {
      const ar = this._simd;
      const pinLin = (l) => {
        if ((l.inn & 3) !== 0) return;
        l.wp = ar.copyF32(l.w);
        l.bp = l.b ? ar.copyF32(l.b) : 0;
      };
      for (const Ly of this.layers) { pinLin(Ly.qkv); pinLin(Ly.o); pinLin(Ly.f1); pinLin(Ly.f2); }
      pinLin(this.t0); pinLin(this.t2);
      this._t0p = ar.allocBytes(this.t0.out * 4);
      this._cp = ar.allocBytes(this.t2.out * 4);
      this._catp = ar.allocBytes(3 * this.d * 4);
    }
    this._cap = 0;
    this._ensureCap(maxToks);
  }

  _ensureCap(cap) {
    if (cap <= this._cap) return;
    const d = this.d;
    this._cap = cap;
    if (this._simd) {
      const ar = this._simd;
      this._Xp = ar.allocBytes(cap * d * 4);
      this._Ap = ar.allocBytes(cap * d * 4);
      this._QKVp = ar.allocBytes(cap * 3 * d * 4);
      this._Yp = ar.allocBytes(cap * d * 4);
      this._O1p = ar.allocBytes(cap * d * 4);
      this._Fp = ar.allocBytes(cap * this.ffn * d * 4);
      this._SCp = ar.allocBytes(cap * 4);
      this._PAIRp = this.beta ? ar.allocBytes(cap * cap) : 0;
      this._X = ar.f32(this._Xp, cap * d);
      this._A = ar.f32(this._Ap, cap * d);
      this._QKV = ar.f32(this._QKVp, cap * 3 * d);
      this._Y = ar.f32(this._Yp, cap * d);
      this._O1 = ar.f32(this._O1p, cap * d);
      this._F = ar.f32(this._Fp, cap * this.ffn * d);
      this._SC = ar.f32(this._SCp, cap);
      this._PAIR = this.beta ? ar.u8(this._PAIRp, cap * cap) : null;
      this._cat = ar.f32(this._catp, 3 * d);
      this._t0 = ar.f32(this._t0p, this.t0.out);
      this._c = ar.f32(this._cp, this.t2.out);
    } else {
      this._X = new Float32Array(cap * d);
      this._A = new Float32Array(cap * d);
      this._QKV = new Float32Array(cap * 3 * d);
      this._Y = new Float32Array(cap * d);
      this._O1 = new Float32Array(cap * d);
      this._F = new Float32Array(cap * this.ffn * d);
      this._SC = new Float32Array(cap);
      this._PAIR = this.beta ? new Uint8Array(cap * cap) : null;
    }
    this._tokBonds = new Array(cap);
  }

  static load(base) {
    const m = JSON.parse(readFileSync(`${base}.json`, 'utf8')), buf = readFileSync(`${base}.bin`);
    return new SPPolicy5(m, new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length)));
  }

  static dense(l, x, xo, y, yo, act) {
    const { w, b, out, inn } = l;
    for (let o = 0; o < out; o++) {
      let s = b ? b[o] : 0; const row = o * inn;
      for (let i = 0; i < inn; i++) s += w[row + i] * x[xo + i];
      y[yo + o] = act === 1 ? (s < 0 ? 0 : s) : act === 2 ? gelu(s) : s;
    }
  }

  static denseBatch(l, X, Y, T, act) {
    const { w, b, out, inn } = l;
    const out2 = out & ~1;
    const T4 = T & ~3;
    for (let o = 0; o < out2; o += 2) {
      const b0 = b ? b[o] : 0, b1 = b ? b[o + 1] : 0;
      const r0 = o * inn, r1 = r0 + inn;
      let t = 0;
      for (; t < T4; t += 4) {
        const x0o = t * inn, x1o = x0o + inn, x2o = x1o + inn, x3o = x2o + inn;
        let s00 = b0, s01 = b1, s10 = b0, s11 = b1, s20 = b0, s21 = b1, s30 = b0, s31 = b1;
        for (let i = 0; i < inn; i++) {
          const w0 = w[r0 + i], w1 = w[r1 + i];
          const x0 = X[x0o + i], x1 = X[x1o + i], x2 = X[x2o + i], x3 = X[x3o + i];
          s00 += w0 * x0; s01 += w1 * x0;
          s10 += w0 * x1; s11 += w1 * x1;
          s20 += w0 * x2; s21 += w1 * x2;
          s30 += w0 * x3; s31 += w1 * x3;
        }
        const y0 = t * out + o, y1 = y0 + out, y2 = y1 + out, y3 = y2 + out;
        if (act === 0) {
          Y[y0] = s00; Y[y0 + 1] = s01; Y[y1] = s10; Y[y1 + 1] = s11;
          Y[y2] = s20; Y[y2 + 1] = s21; Y[y3] = s30; Y[y3 + 1] = s31;
        } else if (act === 2) {
          Y[y0] = gelu(s00); Y[y0 + 1] = gelu(s01); Y[y1] = gelu(s10); Y[y1 + 1] = gelu(s11);
          Y[y2] = gelu(s20); Y[y2 + 1] = gelu(s21); Y[y3] = gelu(s30); Y[y3 + 1] = gelu(s31);
        } else {
          Y[y0] = s00 < 0 ? 0 : s00; Y[y0 + 1] = s01 < 0 ? 0 : s01; Y[y1] = s10 < 0 ? 0 : s10; Y[y1 + 1] = s11 < 0 ? 0 : s11;
          Y[y2] = s20 < 0 ? 0 : s20; Y[y2 + 1] = s21 < 0 ? 0 : s21; Y[y3] = s30 < 0 ? 0 : s30; Y[y3 + 1] = s31 < 0 ? 0 : s31;
        }
      }
      for (; t < T; t++) {
        const xo = t * inn;
        let s0 = b0, s1 = b1;
        for (let i = 0; i < inn; i++) { const xv = X[xo + i]; s0 += w[r0 + i] * xv; s1 += w[r1 + i] * xv; }
        const yo = t * out + o;
        if (act === 0) { Y[yo] = s0; Y[yo + 1] = s1; }
        else if (act === 2) { Y[yo] = gelu(s0); Y[yo + 1] = gelu(s1); }
        else { Y[yo] = s0 < 0 ? 0 : s0; Y[yo + 1] = s1 < 0 ? 0 : s1; }
      }
    }
    if (out2 < out) {
      const o = out2, bo = b ? b[o] : 0, row = o * inn;
      for (let t = 0; t < T; t++) {
        const xo = t * inn;
        let s = bo;
        for (let i = 0; i < inn; i++) s += w[row + i] * X[xo + i];
        Y[t * out + o] = act === 1 ? (s < 0 ? 0 : s) : act === 2 ? gelu(s) : s;
      }
    }
  }

  static layerNorm(p, x, xo, y, yo, n) {
    let mu = 0; for (let i = 0; i < n; i++) mu += x[xo + i]; mu /= n;
    let v = 0; for (let i = 0; i < n; i++) { const t = x[xo + i] - mu; v += t * t; } v /= n;
    const r = 1 / Math.sqrt(v + 1e-5);
    const pw = p.w, pb = p.b;
    for (let i = 0; i < n; i++) y[yo + i] = (x[xo + i] - mu) * r * pw[i] + pb[i];
  }

  _row(l0, l2, segs, obs, r, h0, out, oo, rowBias) {
    const l0out = l0.out, l0inn = l0.inn, l0w = l0.w, l0b = l0.b;
    if (rowBias) {
      const rb = r * l0out;
      for (let o = 0; o < l0out; o++) h0[o] = l0b[o] + rowBias[rb + o];
    } else {
      for (let o = 0; o < l0out; o++) h0[o] = l0b[o];
    }
    for (let si = 0; si < segs.length; si++) {
      const s = segs[si];
      const base = s.L.offset + r * s.L.width;
      if (s.kind === 'num') {
        const num = s.num, nn = num.length, col = s.col;
        for (let o = 0; o < l0out; o++) {
          let t = 0; const row = o * l0inn + col;
          for (let i = 0; i < nn; i++) t += l0w[row + i] * obs[base + num[i]];
          h0[o] += t;
        }
      } else {
        let code = Math.round(obs[base + s.field]); if (!(code >= 0)) code = 0; if (code > s.n - 1) code = s.n - 1;
        const T = s.T, at = code * l0out;
        for (let o = 0; o < l0out; o++) h0[o] += T[at + o];
      }
    }
    for (let o = 0; o < l0out; o++) h0[o] = gelu(h0[o]);
    SPPolicy5.dense(l2, h0, 0, out, oo, 0);
  }

  _encodeBlock(B, obs, dstX, dstBonds, spanRow, t0) {
    const d = this.d, m = this.m, h0 = this._h0, typ = this.typ;
    const { L, j } = B, ty = (j + 1) * d;
    spanRow.fill(-1);
    let t = t0;
    for (let r = 0; r < L.count; r++) {
      const base = L.offset + r * L.width;
      if (B.name !== 'bonds' && !(obs[base] > 0.5)) continue;
      const xo = t * d;
      this._row(B.l0, B.l2, B.segs, obs, r, h0, dstX, xo, B.rowBias);
      for (let k = 0; k < d; k++) dstX[xo + k] += typ[ty + k];
      let bonds = null;
      if (B.memb) {
        if (B.planM) {
          bonds = []; for (let k = 0; k < m.NB; k++) if (obs[base + 1 + k] + obs[base + 1 + m.NB + k] > 0) bonds.push(k);
        } else {
          let code = Math.round(obs[base + B.pf]); if (!(code >= 0)) code = 0; if (code > m.pieceVocab - 1) code = m.pieceVocab - 1;
          bonds = this.member.get(code) || null;
        }
        if (bonds && bonds.length) {
          const W = B.memb.w, NB = B.memb.inn;
          for (let bi = 0; bi < bonds.length; bi++) {
            const bk = bonds[bi];
            for (let o = 0; o < d; o++) dstX[xo + o] += W[o * NB + bk];
          }
        }
      }
      spanRow[r] = t;
      dstBonds[t] = bonds;
      t++;
    }
    return t;
  }

  /** Pre-encode all blocks whose input slices do NOT overlap [patchOff, patchOff + patchLen). */
  prepareBase(obs, patchOff, patchLen) {
    const d = this.d, patchEnd = patchOff + patchLen;
    const overlaps = (parts) => {
      for (let i = 0; i < parts.length; i++) {
        const L = parts[i];
        if (L.offset < patchEnd && L.offset + L.count * L.width > patchOff) return true;
      }
      return false;
    };
    let gVec = null;
    if (!overlaps(this.gParts)) {
      gVec = new Float32Array(d);
      this._row(this.g0, this.g2, this.gfold.segs, obs, 0, this._h0, gVec, 0, null);
      for (let k = 0; k < d; k++) gVec[k] += this.typ[k];
    }
    const blockCaches = new Array(this.blocks.length);
    for (let bi = 0; bi < this.blocks.length; bi++) {
      const B = this.blocks[bi];
      if (overlaps(B.parts)) { blockCaches[bi] = null; continue; }
      const span = new Int32Array(B.L.count);
      const tmpBonds = new Array(B.L.count);
      const tmpX = new Float32Array(B.L.count * d);
      const cnt = this._encodeBlock(B, obs, tmpX, tmpBonds, span, 0);
      blockCaches[bi] = { cnt, vecs: tmpX.subarray(0, cnt * d), bonds: tmpBonds.slice(0, cnt), span };
    }
    return { gVec, blockCaches };
  }

  /** Forward using a prepareBase() cache for invariant blocks; supports joint picker ref. */
  forwardPatched(obs, cache, mask = null, ref = null) {
    const d = this.d, X = this._X, tokBonds = this._tokBonds, span = this._span;
    if (cache.gVec) X.set(cache.gVec, 0);
    else {
      this._row(this.g0, this.g2, this.gfold.segs, obs, 0, this._h0, X, 0, null);
      for (let k = 0; k < d; k++) X[k] += this.typ[k];
    }
    tokBonds[0] = null;
    let T = 1;
    const bcs = cache.blockCaches;
    for (let bi = 0; bi < this.blocks.length; bi++) {
      const B = this.blocks[bi], bc = bcs[bi], sp = span[B.name];
      if (bc) {
        if (bc.cnt > 0) {
          X.set(bc.vecs, T * d);
          for (let i = 0; i < bc.cnt; i++) tokBonds[T + i] = bc.bonds[i];
        }
        const srcSp = bc.span;
        for (let r = 0; r < srcSp.length; r++) sp[r] = srcSp[r] >= 0 ? T + srcSp[r] : -1;
        T += bc.cnt;
      } else {
        T = this._encodeBlock(B, obs, X, tokBonds, sp, T);
      }
    }
    return this._runTower(obs, mask, T, ref);
  }

  // (P2 11-16) a joint picker head (manifest joint 1 | 2): ref = lastRef of the current layout's own forward ({ pool, toks }; null = the
  // current layout itself, difference 0); joint 1: the head sees [pool, pool - ref.pool]; joint 2: [pool, pool of (tokens - ref.toks)]
  forward(obs, mask, ref = null) {
    const d = this.d, X = this._X, tokBonds = this._tokBonds, span = this._span;
    this._row(this.g0, this.g2, this.gfold.segs, obs, 0, this._h0, X, 0, null);
    for (let k = 0; k < d; k++) X[k] += this.typ[k];
    tokBonds[0] = null;
    let T = 1;
    for (let bi = 0; bi < this.blocks.length; bi++) {
      const B = this.blocks[bi];
      T = this._encodeBlock(B, obs, X, tokBonds, span[B.name], T);
    }
    return this._runTower(obs, mask, T, ref);
  }

  _runTower(obs, mask, T, ref) {
    const d = this.d, m = this.m, H = this.H, dh = this.dh, d3 = 3 * d;
    const X = this._X, A = this._A, qkv = this._QKV, Y = this._Y, O1 = this._O1, F = this._F, sc = this._SC;
    const tokBonds = this._tokBonds, span = this._span;
    const pair = this._PAIR;
    if (pair) {
      pair.fill(0, 0, T * T);
      const bondTok = span.bonds;
      if (bondTok) {
        for (let i = 0; i < T; i++) {
          const bs = tokBonds[i];
          if (!bs) continue;
          for (let bi = 0; bi < bs.length; bi++) {
            const t = bondTok[bs[bi]];
            if (t >= 0) { pair[i * T + t] = 1; pair[t * T + i] = 1; }
          }
        }
      }
    }
    const sq = 1 / Math.sqrt(dh);
    const simd = this._simd;
    const useAttnSimd = !!(simd && (dh & 3) === 0);
    const d3B = d3 * 4, dB = d * 4;
    for (let li = 0; li < this.layers.length; li++) {
      const Ly = this.layers[li];
      for (let i = 0; i < T; i++) SPPolicy5.layerNorm(Ly.ln1, X, i * d, A, i * d, d);
      if (simd && Ly.qkv.wp) simd.gemm_nt(this._Ap, Ly.qkv.wp, Ly.qkv.bp, this._QKVp, T, Ly.qkv.out, Ly.qkv.inn, 0);
      else SPPolicy5.denseBatch(Ly.qkv, A, qkv, T, 0);
      if (Ly.qn) {
        for (let i = 0; i < T; i++) {
          const qi0 = i * d3;
          for (let h = 0; h < H; h++) {
            const off = qi0 + h * dh;
            SPPolicy5.layerNorm(Ly.qn, qkv, off, qkv, off, dh);
            SPPolicy5.layerNorm(Ly.kn, qkv, off + d, qkv, off + d, dh);
          }
        }
      }
      if (useAttnSimd) {
        const qkvp = this._QKVp, scp = this._SCp, yp = this._Yp, pairp = this._PAIRp;
        const kBase0 = qkvp + dB, vBase0 = qkvp + 2 * dB;
        const qkRow = simd.attn_qk_row, pvRow = simd.attn_pv_row;
        for (let i = 0; i < T; i++) {
          const qiBaseB = qkvp + i * d3B, yiBaseB = yp + i * dB, pRowP = pairp ? pairp + i * T : 0;
          for (let h = 0; h < H; h++) {
            const hOffB = h * dh * 4, bh = this.beta ? this.beta[h] : 0;
            const mx = qkRow(qiBaseB + hOffB, kBase0 + hOffB, d3B, scp, pRowP, T, dh, sq, bh);
            let z = 0;
            for (let j = 0; j < T; j++) { const e = Math.exp(sc[j] - mx); sc[j] = e; z += e; }
            const invZ = 1 / z;
            for (let j = 0; j < T; j++) sc[j] *= invZ;
            pvRow(vBase0 + hOffB, d3B, scp, yiBaseB + hOffB, T, dh);
          }
        }
      } else {
        for (let i = 0; i < T; i++) {
          const qiBase = i * d3, yiBase = i * d, pRow = i * T;
          for (let h = 0; h < H; h++) {
            const hOff = h * dh, qo = qiBase + hOff, bh = this.beta ? this.beta[h] : 0;
            let mx = -Infinity;
            for (let j = 0; j < T; j++) {
              let s = 0; const ko = j * d3 + d + hOff;
              for (let k = 0; k < dh; k++) s += qkv[qo + k] * qkv[ko + k];
              s *= sq;
              if (pair && pair[pRow + j]) s += bh;
              sc[j] = s;
              if (s > mx) mx = s;
            }
            let z = 0;
            for (let j = 0; j < T; j++) { const e = Math.exp(sc[j] - mx); sc[j] = e; z += e; }
            const invZ = 1 / z;
            const yo = yiBase + hOff;
            for (let k = 0; k < dh; k++) Y[yo + k] = 0;
            for (let j = 0; j < T; j++) {
              const p = sc[j] * invZ, vo = j * d3 + 2 * d + hOff;
              for (let k = 0; k < dh; k++) Y[yo + k] += p * qkv[vo + k];
            }
          }
        }
      }
      if (simd && Ly.o.wp) simd.gemm_nt(this._Yp, Ly.o.wp, Ly.o.bp, this._O1p, T, Ly.o.out, Ly.o.inn, 0);
      else SPPolicy5.denseBatch(Ly.o, Y, O1, T, 0);
      const Td = T * d;
      for (let k = 0; k < Td; k++) X[k] += O1[k];
      for (let i = 0; i < T; i++) SPPolicy5.layerNorm(Ly.ln2, X, i * d, A, i * d, d);
      if (simd && Ly.f1.wp) {
        simd.gemm_nt(this._Ap, Ly.f1.wp, Ly.f1.bp, this._Fp, T, Ly.f1.out, Ly.f1.inn, 0);
        const Tf = T * Ly.f1.out;
        for (let k = 0; k < Tf; k++) F[k] = gelu(F[k]);
      } else SPPolicy5.denseBatch(Ly.f1, A, F, T, 2);
      if (simd && Ly.f2.wp) simd.gemm_nt(this._Fp, Ly.f2.wp, Ly.f2.bp, this._O1p, T, Ly.f2.out, Ly.f2.inn, 0);
      else SPPolicy5.denseBatch(Ly.f2, F, O1, T, 0);
      for (let k = 0; k < Td; k++) X[k] += O1[k];
    }
    for (let i = 0; i < T; i++) SPPolicy5.layerNorm(this.lnf, X, i * d, X, i * d, d);
    // ---- pooling: [global token, mean, max] over the present tokens except the global one
    const cat = this._cat;
    for (let k = 0; k < d; k++) cat[k] = X[k];
    if (T > 1) {
      for (let k = 0; k < d; k++) { cat[d + k] = 0; cat[2 * d + k] = -Infinity; }
      for (let i = 1; i < T; i++) {
        const xo = i * d;
        for (let k = 0; k < d; k++) {
          const v = X[xo + k];
          cat[d + k] += v;
          if (v > cat[2 * d + k]) cat[2 * d + k] = v;
        }
      }
      const invTm1 = 1 / (T - 1);
      for (let k = 0; k < d; k++) cat[d + k] *= invTm1;
    } else {
      for (let k = d; k < 3 * d; k++) cat[k] = 0;
    }
    let hin = cat;
    if (m.joint) {
      // Snapshot reference only when ref is null (candidate 0) so reusing _X/_cat never clobbers ref
      if (!ref) {
        const poolCopy = Float32Array.from(cat);
        let toksCopy = null, flatCopy = null;
        if (m.joint === 2) {
          flatCopy = Float32Array.from(X.subarray(0, T * d));
          toksCopy = new Array(T);
          for (let i = 0; i < T; i++) toksCopy[i] = flatCopy.subarray(i * d, (i + 1) * d);
        }
        this.lastRef = { pool: poolCopy, toks: toksCopy, flat: flatCopy, T };
      }
      hin = this._hin;
      hin.set(cat, 0);
      hin.fill(0, 3 * d, 6 * d);
      if (m.joint === 2) {
        if (ref && (ref.T === T || (ref.toks && ref.toks.length === T))) {
          const rf = ref.flat;
          if (rf) {
            for (let k = 0; k < d; k++) hin[3 * d + k] = X[k] - rf[k];
            if (T > 1) {
              for (let k = 0; k < d; k++) { hin[4 * d + k] = 0; hin[5 * d + k] = -Infinity; }
              for (let i = 1; i < T; i++) {
                const xo = i * d;
                for (let k = 0; k < d; k++) { const v = X[xo + k] - rf[xo + k]; hin[4 * d + k] += v; if (v > hin[5 * d + k]) hin[5 * d + k] = v; }
              }
              const invTm1 = 1 / (T - 1);
              for (let k = 0; k < d; k++) hin[4 * d + k] *= invTm1;
            }
          } else {
            const rt = ref.toks;
            for (let k = 0; k < d; k++) hin[3 * d + k] = X[k] - rt[0][k];
            if (T > 1) {
              for (let k = 0; k < d; k++) { hin[4 * d + k] = 0; hin[5 * d + k] = -Infinity; }
              for (let i = 1; i < T; i++) {
                const xo = i * d, yr = rt[i];
                for (let k = 0; k < d; k++) { const v = X[xo + k] - yr[k]; hin[4 * d + k] += v; if (v > hin[5 * d + k]) hin[5 * d + k] = v; }
              }
              const invTm1 = 1 / (T - 1);
              for (let k = 0; k < d; k++) hin[4 * d + k] *= invTm1;
            }
          }
        }
      } else if (ref) {
        for (let k = 0; k < 3 * d; k++) hin[3 * d + k] = cat[k] - ref.pool[k];
      }
    }
    const t0 = this._t0, c = this._c;
    SPPolicy5.dense(this.t0, hin, 0, t0, 0, 1); SPPolicy5.dense(this.t2, t0, 0, c, 0, 1);
    // ---- heads
    const logits = this.logits; logits.fill(-1e9);
    for (let q = 0; q < this.sc.out; q++) if (!mask || mask[q]) { let s = this.sc.b[q]; for (let i = 0; i < this.sc.inn; i++) s += this.sc.w[q * this.sc.inn + i] * c[i]; logits[q] = s; }
    let k = this.sc.out;
    for (const n of m.pointer) {
      const { p0, p2 } = this.ptr[n], cnt = n === 'bands' ? m.band.count : m.layout[n].count, hd = p0.inn - c.length;
      let need = false; for (let r = 0; r < cnt; r++) if (!mask || mask[k + r]) { need = true; break; }
      if (!need) { k += cnt; continue; }
      const { cc, hid } = this._ptrBuf[n];
      for (let jj = 0; jj < p0.out; jj++) { let s = p0.b[jj]; const row = jj * p0.inn + hd; for (let i = 0; i < c.length; i++) s += p0.w[row + i] * c[i]; cc[jj] = s; }
      const bh0 = n === 'bands' ? this._bh0 : null, bh = n === 'bands' ? this._bh : null;
      for (let r = 0; r < cnt; r++, k++) {
        if (mask && !mask[k]) continue;
        let h, ho = 0;
        if (n === 'bands') {
          for (let o = 0; o < this.b0.out; o++) bh0[o] = this.b0.b[o];
          for (const s of this.bfold.segs) {
            const base = s.L.offset + r * s.L.width;
            if (s.kind === 'num') { const num = s.num; for (let o = 0; o < this.b0.out; o++) { let t = 0; const row = o * this.b0.inn + s.col; for (let i = 0; i < num.length; i++) t += this.b0.w[row + i] * obs[base + num[i]]; bh0[o] += t; } }
            else { let code = Math.round(obs[base + s.field]); if (!(code >= 0)) code = 0; if (code > s.n - 1) code = s.n - 1; for (let o = 0; o < this.b0.out; o++) bh0[o] += s.T[code * this.b0.out + o]; }
          }
          for (let o = 0; o < this.b0.out; o++) if (bh0[o] < 0) bh0[o] = 0;
          SPPolicy5.dense(this.b2, bh0, 0, bh, 0, 1); h = bh; ho = 0;
        } else {
          const t = span[n][r]; if (t < 0) continue;
          h = X; ho = t * d;
        }
        for (let jj = 0; jj < p0.out; jj++) { let s = cc[jj]; const row = jj * p0.inn; for (let i = 0; i < hd; i++) s += p0.w[row + i] * h[ho + i]; hid[jj] = s < 0 ? 0 : s; }
        let s = p2.b[0]; for (let jj = 0; jj < p2.inn; jj++) s += p2.w[jj] * hid[jj];
        logits[k] = s;
      }
    }
    return { logits, tokens: T };
  }
}
