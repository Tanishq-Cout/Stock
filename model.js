// CNN-BiLSTM-attention forward pass in plain JavaScript.
// Mirrors the PyTorch model in mitbih_cnn_bilstm_final.ipynb (batch norm folded into the convolutions).
(function (root) {
  'use strict';

  function halfToFloat(h) {
    const s = (h & 0x8000) >> 15, e = (h & 0x7c00) >> 10, f = h & 0x03ff;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  function loadWeights(buffer, spec) {
    const h = new Uint16Array(buffer), all = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) all[i] = halfToFloat(h[i]);
    const T = {};
    for (const [name, shape, off] of spec.tensors) {
      const n = shape.reduce((a, b) => a * b, 1);
      T[name] = all.subarray(off, off + n);
    }
    return { T, mu: spec.rr_mu, sd: spec.rr_sd };
  }

  // x: C_in x L (row-major) -> C_out x L, same padding, + bias, ReLU, then max-pool 2
  function convBlock(x, cin, L, w, b, cout, k) {
    const pad = k >> 1, y = new Float32Array(cout * L);
    for (let o = 0; o < cout; o++) {
      const yo = o * L, bo = b[o];
      for (let t = 0; t < L; t++) y[yo + t] = bo;
      for (let c = 0; c < cin; c++) {
        const xc = c * L, wb = (o * cin + c) * k;
        for (let j = 0; j < k; j++) {
          const wv = w[wb + j], sh = j - pad;
          const t0 = Math.max(0, -sh), t1 = Math.min(L, L - sh);
          for (let t = t0; t < t1; t++) y[yo + t] += wv * x[xc + t + sh];
        }
      }
    }
    const L2 = L >> 1, z = new Float32Array(cout * L2);
    for (let o = 0; o < cout; o++)
      for (let t = 0; t < L2; t++) {
        const a = y[o * L + 2 * t], c = y[o * L + 2 * t + 1];
        z[o * L2 + t] = Math.max(0, a > c ? a : c);
      }
    return z;
  }

  const sig = v => 1 / (1 + Math.exp(-v));

  // one LSTM direction over seq (T x D), returns T x H
  function lstmDir(seq, T, D, Wih, Whh, bias, H, reverse) {
    const out = new Float32Array(T * H), h = new Float32Array(H), c = new Float32Array(H), g = new Float32Array(4 * H);
    for (let s = 0; s < T; s++) {
      const t = reverse ? T - 1 - s : s, xo = t * D;
      for (let r = 0; r < 4 * H; r++) {
        let acc = bias[r];
        const wi = r * D, wh = r * H;
        for (let d = 0; d < D; d++) acc += Wih[wi + d] * seq[xo + d];
        for (let d = 0; d < H; d++) acc += Whh[wh + d] * h[d];
        g[r] = acc;
      }
      for (let j = 0; j < H; j++) {           // gate order i, f, g, o
        const ig = sig(g[j]), fg = sig(g[H + j]), gg = Math.tanh(g[2 * H + j]), og = sig(g[3 * H + j]);
        c[j] = fg * c[j] + ig * gg;
        h[j] = og * Math.tanh(c[j]);
        out[t * H + j] = h[j];
      }
    }
    return out;
  }

  function biLSTM(seq, T, D, W, layer, H) {
    const f = lstmDir(seq, T, D, W[`lstm.weight_ih_${layer}`], W[`lstm.weight_hh_${layer}`], W[`lstm.bias_${layer}`], H, false);
    const b = lstmDir(seq, T, D, W[`lstm.weight_ih_${layer}_reverse`], W[`lstm.weight_hh_${layer}_reverse`], W[`lstm.bias_${layer}_reverse`], H, true);
    const out = new Float32Array(T * 2 * H);
    for (let t = 0; t < T; t++)
      for (let j = 0; j < H; j++) { out[t * 2 * H + j] = f[t * H + j]; out[t * 2 * H + H + j] = b[t * H + j]; }
    return out;
  }

  // y = x W^T + b for x (T x I), W (O x I), rows offset into W
  function linear(x, T, I, W, b, O, wOff = 0, bOff = 0) {
    const y = new Float32Array(T * O);
    for (let t = 0; t < T; t++)
      for (let o = 0; o < O; o++) {
        let acc = b ? b[bOff + o] : 0;
        const wr = (wOff + o) * I, xr = t * I;
        for (let i = 0; i < I; i++) acc += W[wr + i] * x[xr + i];
        y[t * O + o] = acc;
      }
    return y;
  }

  function softmaxInPlace(a, off, n) {
    let m = -Infinity;
    for (let i = 0; i < n; i++) m = Math.max(m, a[off + i]);
    let s = 0;
    for (let i = 0; i < n; i++) { a[off + i] = Math.exp(a[off + i] - m); s += a[off + i]; }
    for (let i = 0; i < n; i++) a[off + i] /= s;
  }

  // beat: Float32Array(160) z-scored; rr: 5 raw RR features. Returns {probs, attention}
  function forward(model, beat, rr) {
    const W = model.T;
    let x = convBlock(beat, 1, 160, W['conv0.w'], W['conv0.b'], 64, 7);
    x = convBlock(x, 64, 80, W['conv1.w'], W['conv1.b'], 128, 5);
    x = convBlock(x, 128, 40, W['conv2.w'], W['conv2.b'], 256, 3);
    const T = 20, D = 256;
    const seq = new Float32Array(T * D);                 // channels x time -> time x channels
    for (let c = 0; c < D; c++) for (let t = 0; t < T; t++) seq[t * D + c] = x[c * T + t];
    let h = biLSTM(seq, T, D, W, 'l0', 128);
    h = biLSTM(h, T, D, W, 'l1', 128);

    // multi-head self-attention, 8 heads of 32
    const Wi = W['attn.in_proj_weight'], bi = W['attn.in_proj_bias'];
    const q = linear(h, T, D, Wi, bi, D, 0, 0), k = linear(h, T, D, Wi, bi, D, D, D), v = linear(h, T, D, Wi, bi, D, 2 * D, 2 * D);
    const ctx = new Float32Array(T * D), sc = new Float32Array(T), scale = 1 / Math.sqrt(32);
    for (let hd = 0; hd < 8; hd++) {
      const o = hd * 32;
      for (let i = 0; i < T; i++) {
        for (let j = 0; j < T; j++) {
          let s = 0;
          for (let d = 0; d < 32; d++) s += q[i * D + o + d] * k[j * D + o + d];
          sc[j] = s * scale;
        }
        softmaxInPlace(sc, 0, T);
        for (let d = 0; d < 32; d++) {
          let s = 0;
          for (let j = 0; j < T; j++) s += sc[j] * v[j * D + o + d];
          ctx[i * D + o + d] = s;
        }
      }
    }
    const a = linear(ctx, T, D, W['attn.out_proj.weight'], W['attn.out_proj.bias'], D);

    // residual + LayerNorm
    const n = new Float32Array(T * D), g = W['norm.weight'], nb = W['norm.bias'];
    for (let t = 0; t < T; t++) {
      let m = 0;
      for (let d = 0; d < D; d++) { n[t * D + d] = h[t * D + d] + a[t * D + d]; m += n[t * D + d]; }
      m /= D;
      let vv = 0;
      for (let d = 0; d < D; d++) { const e = n[t * D + d] - m; vv += e * e; }
      const inv = 1 / Math.sqrt(vv / D + 1e-5);
      for (let d = 0; d < D; d++) n[t * D + d] = (n[t * D + d] - m) * inv * g[d] + nb[d];
    }

    // attention pooling over time
    const att = linear(n, T, D, W['pool.weight'], W['pool.bias'], 1);
    softmaxInPlace(att, 0, T);
    const z = new Float32Array(D + 32);
    for (let t = 0; t < T; t++) for (let d = 0; d < D; d++) z[d] += att[t] * n[t * D + d];

    // RR branch
    const rn = new Float32Array(5);
    for (let i = 0; i < 5; i++) rn[i] = (rr[i] - model.mu[i]) / model.sd[i];
    const r = linear(rn, 1, 5, W['rr_mlp.0.weight'], W['rr_mlp.0.bias'], 32);
    for (let i = 0; i < 32; i++) z[D + i] = Math.max(0, r[i]);

    let u = linear(z, 1, 288, W['head.0.weight'], W['head.0.bias'], 128).map(v2 => Math.max(0, v2));
    u = linear(u, 1, 128, W['head.3.weight'], W['head.3.bias'], 64).map(v2 => Math.max(0, v2));
    const logits = linear(u, 1, 64, W['head.6.weight'], W['head.6.bias'], 6);
    softmaxInPlace(logits, 0, 6);
    return { probs: Array.from(logits), attention: Array.from(att) };
  }

  // ---- preprocessing (identical to the notebook) ----
  function rrFeatures(pos, fs) {
    const n = pos.length, rr = new Float64Array(n - 1);
    let tot = 0;
    for (let i = 0; i < n - 1; i++) { rr[i] = (pos[i + 1] - pos[i]) / fs; tot += rr[i]; }
    const mean = tot / (n - 1), F = new Array(n);
    let win = [];
    for (let i = 0; i < n; i++) {
      const pre = i === 0 ? rr[0] : rr[i - 1], post = i === n - 1 ? rr[n - 2] : rr[i];
      win.push(pre); if (win.length > 10) win.shift();
      const local = win.reduce((a, b) => a + b, 0) / win.length;
      F[i] = [pre, post, pre / local, post / pre, pre / mean];
    }
    return F;
  }

  // raw: Float32Array(320) filtered window; resample rows from manifest
  function prepBeat(raw, rows) {
    const x = new Float32Array(160);
    for (let n = 0; n < 160; n++) {
      const [a, w] = rows[n];
      let s = 0;
      for (let j = 0; j < w.length; j++) s += w[j] * raw[a + j];
      x[n] = s;
    }
    let m = 0; for (let i = 0; i < 160; i++) m += x[i]; m /= 160;
    let v = 0; for (let i = 0; i < 160; i++) v += (x[i] - m) ** 2;
    const sd = Math.sqrt(v / 160) + 1e-6;
    for (let i = 0; i < 160; i++) x[i] = (x[i] - m) / sd;
    return x;
  }

  root.ECGNet = { loadWeights, forward, rrFeatures, prepBeat };
})(typeof window !== 'undefined' ? window : globalThis);
