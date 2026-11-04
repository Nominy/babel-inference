#!/usr/bin/env node
// Seeded stress of the PATCHED ORT WebGPU kernels (build/ort-kernel-transforms.mjs) in headless Chromium on this
// machine's GPU: random single-operator graphs (LayerNormalization, MatMul, Gemm, Conv, Add/Sub/Mul/Div,
// MatMulNBits) over shipped and random shapes and value ranges (large magnitudes, near-constant rows, fp16 limits,
// subnormals, cancellation), compared element-wise with a float64 CPU reference on the exact stored inputs.
//
// Tolerances (u = 2^-24): products/sums accumulated in f32 -> (2K + 8)·u·Σ|a·b| (+ half an fp16 ulp of the output
// for fp16 storage); LayerNormalization -> |γ|·(2D + 8)·u·max|x - x0| / sqrt(var + ε) + 8u|y| + 2u|β| (+ fp16 half
// ulp); Add/Sub/Mul exactly rounded, Div 3 ulp, subnormals may flush. A finite reference within the storage range
// must give a finite output. fp16 accumulation (the unpatched kernels) exceeds these bounds by ~2^13.
//
// Usage (in a detached psmux session): node scripts/test-webgpu-kernel-stress.mjs --out <run dir> [--seed 1] [--cases 2000]
//   [--families layernorm,matmul,gemm,conv,binary,matmulnbits,connector,naive] [--bench <runs>]
// --bench N runs every case N times and records the GPU time per run (ORT timestamp profiling).
// <run dir>: status.json (atomic live state), events.jsonl, results.jsonl (one receipt per case; resume skips them),
// failures.jsonl, summary.json, exit.json. Stop: create <run dir>/STOP (finishes the current case). Rerun = resume.
import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { chromium } from 'playwright';
import { createOrtJsepBuildOptions } from '../build/ort-jsep-options.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = new Map();
for (let index = 2; index < process.argv.length; index += 2) args.set(process.argv[index].replace(/^--/, ''), process.argv[index + 1]);
const out = args.get('out'), firstSeed = Number(args.get('seed') ?? 1), cases = Number(args.get('cases') ?? 2000);
const families = (args.get('families') ?? 'layernorm,matmul,gemm,conv,binary,matmulnbits').split(',');
const benchRuns = Number(args.get('bench') ?? 0);
if (!out || !(process.env.PSMUX_SESSION_NAME || process.env.TMUX)) throw new Error('Detached psmux and --out required');
if (!Number.isSafeInteger(firstSeed) || !Number.isSafeInteger(cases) || cases < 1) throw new Error('Invalid --seed/--cases');
fs.mkdirSync(out, { recursive: true });

// ---------------------------------------------------------------------------------------------- numbers
const U = 2 ** -24, HALF_MAX = 65504;
function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function roundEven(value) {
  const floor = Math.floor(value), fraction = value - floor;
  return fraction > 0.5 ? floor + 1 : fraction < 0.5 ? floor : floor % 2 ? floor + 1 : floor;
}
/** IEEE binary16 bits of a double, round to nearest even. */
function halfBits(x) {
  if (Number.isNaN(x)) return 0x7e00;
  const sign = x < 0 || Object.is(x, -0) ? 0x8000 : 0, a = Math.abs(x);
  if (a >= 65520) return sign | 0x7c00;
  if (a < 2 ** -14) return sign | roundEven(a / 2 ** -24);
  let exponent = Math.floor(Math.log2(a));
  if (2 ** exponent > a) exponent--;
  else if (2 ** (exponent + 1) <= a) exponent++;
  let mantissa = roundEven(a / 2 ** (exponent - 10));
  if (mantissa === 2048) { mantissa = 1024; exponent++; }
  return exponent > 15 ? sign | 0x7c00 : sign | ((exponent + 15) << 10) | (mantissa - 1024);
}
function halfValue(bits) {
  const sign = bits & 0x8000 ? -1 : 1, exponent = (bits >> 10) & 31, mantissa = bits & 1023;
  return exponent === 0 ? sign * mantissa * 2 ** -24 : exponent === 31 ? (mantissa ? NaN : sign * Infinity) : sign * (1024 + mantissa) * 2 ** (exponent - 25);
}

/** A stored tensor: exact values (float64) and the bytes the GPU reads. Inputs are always finite. */
function stored(dtype, values) {
  let result;
  if (dtype === 'float16') {
    const bits = Uint16Array.from(values, halfBits);
    result = { dtype, exact: Float64Array.from(bits, halfValue), bytes: Buffer.from(bits.buffer) };
  } else {
    const data = dtype === 'float32' ? Float32Array.from(values) : Uint8Array.from(values);
    result = { dtype, exact: Float64Array.from(data), bytes: Buffer.from(data.buffer) };
  }
  if (!result.exact.every(Number.isFinite)) throw new Error(`Generated ${dtype} input is not finite in its storage type`);
  return result;
}

// ---------------------------------------------------------------------------------------------- ONNX protobuf
const varint = value => {
  const out = [];
  let v = BigInt(value);
  do { let byte = Number(v & 0x7fn); v >>= 7n; if (v) byte |= 0x80; out.push(byte); } while (v);
  return Buffer.from(out);
};
const cat = (...parts) => Buffer.concat(parts);
const key = (field, wire) => varint((field << 3) | wire);
const int = (field, value) => cat(key(field, 0), varint(value));
const message = (field, body) => cat(key(field, 2), varint(body.length), body);
const text = (field, value) => message(field, Buffer.from(value, 'utf8'));
const ONNX_TYPES = { float32: 1, uint8: 2, float16: 10 };
const tensorType = (dtype, dims) => message(1, cat(int(1, ONNX_TYPES[dtype]), message(2, cat(...dims.map(d => message(1, int(1, d)))))));
const valueInfo = (name, dtype, dims) => cat(text(1, name), message(2, tensorType(dtype, dims)));
/** ints, int lists, or `{ float }` (ONNX attributes are typed: Gemm alpha 1 is FLOAT, not INT). */
function attribute(name, value) {
  if (Array.isArray(value)) return cat(text(1, name), ...value.map(v => int(8, BigInt.asUintN(64, BigInt(v)))), int(20, 7));
  if (typeof value === 'number') return cat(text(1, name), int(3, BigInt.asUintN(64, BigInt(value))), int(20, 2));
  const bytes = Buffer.alloc(4); bytes.writeFloatLE(value.float);
  return cat(text(1, name), key(2, 5), bytes, int(20, 1));
}
/** One-node model: `inputs` are graph inputs (activations), `initializers` constant weights; output `y`. */
function onnxModel({ op, domain = '', attributes = {}, inputs, initializers, inputOrder, output }) {
  const node = cat(...inputOrder.map(name => text(1, name)), text(2, 'y'), text(3, 'node'), text(4, op),
    ...Object.entries(attributes).map(([name, value]) => message(5, attribute(name, value))), ...domain ? [text(7, domain)] : []);
  const graph = cat(message(1, node), text(2, 'stress'),
    ...initializers.map(t => message(5, cat(...t.dims.map(d => int(1, d)), int(2, ONNX_TYPES[t.dtype]), text(8, t.name), message(9, t.bytes)))),
    ...inputs.map(t => message(11, valueInfo(t.name, t.dtype, t.dims))), message(12, valueInfo('y', output.dtype, output.dims)));
  return cat(int(1, 8), text(2, 'babel-kernel-stress'), message(7, graph), message(8, cat(text(1, ''), int(2, 17))),
    ...domain ? [message(8, cat(text(1, domain), int(2, 1)))] : []);
}

// ---------------------------------------------------------------------------------------------- value generators
function generator(random) {
  const uniform = (lo, hi) => lo + (hi - lo) * random();
  const integer = (lo, hi) => lo + Math.floor(random() * (hi - lo + 1));
  const pick = values => values[Math.floor(random() * values.length)];
  const gaussian = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  /** Values of one tensor: a magnitude/structure mode; fp16 tensors stay within ±65504. */
  const values = (n, dtype, scale = 1, modes = ['normal', 'normal', 'uniform', 'subnormal', 'spikes', 'cancel', 'offset']) => {
    const mode = pick(modes), out = new Float64Array(n), limit = dtype === 'float16' ? HALF_MAX : 1e18;
    const tiny = dtype === 'float16' ? 2 ** -14 : 2 ** -126;
    const center = uniform(-1, 1) * scale * 10 ** uniform(0, 2);
    for (let i = 0; i < n; i++) {
      out[i] = mode === 'normal' ? gaussian() * scale
        : mode === 'uniform' ? uniform(-scale, scale)
          : mode === 'subnormal' ? (random() < 0.5 ? uniform(-tiny, tiny) : gaussian() * scale)
            : mode === 'spikes' ? (random() < 0.02 ? pick([-1, 1]) * scale * 30 : random() < 0.5 ? 0 : gaussian() * scale * 1e-2)
              : mode === 'cancel' ? (i % 2 ? -out[i - 1] * (1 + 2 ** -8 * gaussian()) : gaussian() * scale)
                : center + gaussian() * scale * 1e-3;
      out[i] = Math.max(-limit, Math.min(limit, out[i]));
    }
    return out;
  };
  return { uniform, integer, pick, gaussian, values };
}

const ULP_HALF = value => { const a = Math.abs(value); return a < 2 ** -14 ? 2 ** -24 : 2 ** (Math.floor(Math.log2(a)) - 10); };
const storageMax = dtype => dtype === 'float16' ? HALF_MAX : 3.4028234663852886e38;
/** Output rounding allowance: half an ulp of fp16 storage (f32 storage: covered by the arithmetic bound). */
const storageRounding = (dtype, value) => dtype === 'float16' ? 0.5 * ULP_HALF(value) + 2 ** -25 : 2 ** -149;

// ---------------------------------------------------------------------------------------------- case families
/** GEMM-like reference with its f32 accumulation tolerance: y = Σ_k a·b (+bias), tol = (2K+8)u·Σ|a·b| + rounding. */
function accumulate(dtype, K, terms, operands = []) {
  const reference = new Float64Array(terms.length), tolerance = new Float64Array(terms.length);
  let largest = 1;
  for (const operand of operands) for (const value of operand.exact) largest = Math.max(largest, Math.abs(value));
  terms.forEach(([sum, magnitude], index) => {
    reference[index] = sum;
    // f32 subnormal inputs, products or partial sums may flush to zero (WGSL permits it): a flushed input moves
    // its product by at most 2^-126 times the other operand.
    tolerance[index] = (2 * K + 8) * U * magnitude + storageRounding(dtype, sum) + (dtype === 'float32' ? 2 * (K + 1) * 2 ** -126 * largest : 0);
  });
  return { reference, tolerance };
}

function layerNormCase(g) {
  const dtype = g.pick(['float16', 'float16', 'float32']);
  const D = g.pick([768, 768, 256, 64, g.integer(1, 8), g.integer(9, 4096)]), R = g.integer(1, Math.max(1, Math.min(64, Math.floor(200_000 / D))));
  const epsilon = g.pick([1e-5, 1e-5, 1e-5, 1e-12, 1e-3]);
  const rows = [];
  for (let r = 0; r < R; r++) {
    const mode = g.pick(['normal', 'offset', 'offset', 'constant', 'two', 'subnormal', 'spikes', 'extreme']);
    const big = dtype === 'float16' ? 60000 : 1e15, sigma = 10 ** g.uniform(-3, dtype === 'float16' ? 3 : 6);
    const c = g.pick([-1, 1]) * 10 ** g.uniform(0, Math.log10(big)), noise = Math.abs(c) * 10 ** g.uniform(-7, -1);
    for (let j = 0; j < D; j++) {
      // Offset rows near ±60000 plus noise would pass the fp16 range (and store as ±Infinity): clamp to the storage range.
      const value = mode === 'normal' ? g.gaussian() * sigma : mode === 'offset' ? c + g.gaussian() * noise : mode === 'constant' ? c
        : mode === 'two' ? c + (j % 2 ? noise : -noise) : mode === 'subnormal' ? g.uniform(-1, 1) * (dtype === 'float16' ? 6e-5 : 1e-38)
          : mode === 'spikes' ? (g.uniform(0, 1) < 0.01 ? c : 0) : g.pick([-big, big, 0, c]);
      rows.push(Math.max(-storageMax(dtype), Math.min(storageMax(dtype), value)));
    }
  }
  const x = stored(dtype, rows);
  const gammaMode = g.pick(['ones', 'normal', 'normal', 'large', 'tiny']);
  const scale = stored(dtype, Array.from({ length: D }, () => gammaMode === 'ones' ? 1 : gammaMode === 'normal' ? 1 + 0.2 * g.gaussian()
    : gammaMode === 'large' ? g.gaussian() * 100 : g.gaussian() * 1e-3));
  const bias = stored(dtype, Array.from({ length: D }, () => g.uniform(0, 1) < 0.3 ? 0 : g.gaussian()));
  const reference = new Float64Array(R * D), tolerance = new Float64Array(R * D);
  for (let r = 0; r < R; r++) {
    const row = x.exact.subarray(r * D, (r + 1) * D), anchor = row[0];
    let mean = 0, deviation = 0;
    for (const value of row) { mean += value; deviation = Math.max(deviation, Math.abs(value - anchor)); }
    mean /= D;
    let variance = 0;
    for (const value of row) variance += (value - mean) ** 2;
    const sigma = Math.sqrt(variance / D + epsilon);
    for (let j = 0; j < D; j++) {
      const y = (row[j] - mean) / sigma * scale.exact[j] + bias.exact[j];
      reference[r * D + j] = y;
      // Subnormal f32 inputs may flush to zero (WGSL permits it): x, the anchor and the mean each move by < 2^-126.
      const flushed = dtype === 'float32' ? Math.abs(scale.exact[j]) * 3 * 2 ** -126 / sigma : 0;
      tolerance[r * D + j] = Math.abs(scale.exact[j]) * (2 * D + 8) * U * deviation / sigma + 8 * U * Math.abs(y) + 2 * U * Math.abs(bias.exact[j]) + flushed +
        storageRounding(dtype, y);
    }
  }
  return { family: 'layernorm', label: `${dtype} [${R},${D}] eps ${epsilon}`, dtype, model: { op: 'LayerNormalization', attributes: { axis: -1, epsilon: { float: epsilon } },
    inputs: [{ name: 'x', dtype, dims: [R, D], ...x }], initializers: [{ name: 'scale', dims: [D], ...scale }, { name: 'bias', dims: [D], ...bias }],
    inputOrder: ['x', 'scale', 'bias'], output: { dtype, dims: [R, D] } }, reference, tolerance };
}

/** Random MatMul; `naive` forces the MatMulNaive kernel (N < 8, K < 8) on many rows (its benchmark shape). */
function matmulCase(g, naive = false) {
  const dtype = naive ? 'float16' : g.pick(['float16', 'float16', 'float16', 'float32']);
  const shape = naive ? 'naive' : g.pick(['projection', 'projection', 'attention', 'small', 'vecmat', 'random']);
  let aDims, bDims;
  if (shape === 'projection') {
    const [K, N] = g.pick([[768, 3072], [3072, 768], [768, 768], [1542, 256], [256, 3], [64, 1], [g.integer(8, 2048), g.integer(1, 512)]]);
    aDims = [1, g.integer(1, Math.max(1, Math.min(160, Math.floor(1e8 / (K * N))))), K]; bDims = [K, N];
  } else if (shape === 'attention') {
    const T = g.integer(1, 96), S = g.integer(1, 96);
    [aDims, bDims] = g.pick([[[1, 16, T, 48], [1, 16, 48, S]], [[1, 16, T, S], [1, 16, S, 48]], [[2, 16, T, 48], [2, 16, 48, S]]]);
  } else if (shape === 'small' || shape === 'naive') {
    const K = g.integer(1, 7); aDims = [shape === 'naive' ? g.pick([4096, 16384]) : g.integer(1, 64), K]; bDims = [K, g.integer(1, 7)];
  } else if (shape === 'vecmat') {
    const K = g.integer(1, 1024); aDims = [g.integer(2, 8), 1, K]; bDims = [K, g.integer(1, 256)];
  } else {
    const K = g.integer(1, 600), batch = g.pick([[], [g.integer(1, 3)], [2, g.integer(1, 3)]]);
    aDims = [...batch, g.integer(1, 96), K]; bDims = [...g.pick([[], batch]), K, g.integer(1, 96)];
  }
  const K = aDims.at(-1), M = aDims.at(-2), N = bDims.at(-1);
  const batchA = aDims.slice(0, -2), batchB = bDims.slice(0, -2), outBatch = batchA.length >= batchB.length ? batchA : batchB;
  const scaleA = g.pick([1, 1, 4, 1e-2]), scaleB = dtype === 'float16' ? Math.min(g.pick([1, 0.05, 2]), 60 / Math.sqrt(K) / scaleA) : g.pick([1, 0.05, 30]);
  const a = stored(dtype, g.values(aDims.reduce((p, d) => p * d, 1), dtype, scaleA));
  const b = stored(dtype, g.values(bDims.reduce((p, d) => p * d, 1), dtype, scaleB));
  const batches = outBatch.reduce((p, d) => p * d, 1), terms = [];
  for (let batch = 0; batch < batches; batch++) {
    const aBase = (batchA.length ? batch % batchA.reduce((p, d) => p * d, 1) : 0) * M * K;
    const bBase = (batchB.length ? batch % batchB.reduce((p, d) => p * d, 1) : 0) * K * N;
    for (let m = 0; m < M; m++) for (let n = 0; n < N; n++) {
      let sum = 0, magnitude = 0;
      for (let k = 0; k < K; k++) { const p = a.exact[aBase + m * K + k] * b.exact[bBase + k * N + n]; sum += p; magnitude += Math.abs(p); }
      terms.push([sum, magnitude]);
    }
  }
  const bConstant = batchB.length === 0;
  return { family: 'matmul', label: `${dtype} ${shape} ${JSON.stringify(aDims)}x${JSON.stringify(bDims)}`, dtype,
    model: { op: 'MatMul', inputs: [{ name: 'a', dtype, dims: aDims, ...a }, ...bConstant ? [] : [{ name: 'b', dtype, dims: bDims, ...b }]],
      initializers: bConstant ? [{ name: 'b', dims: bDims, ...b }] : [], inputOrder: ['a', 'b'], output: { dtype, dims: [...outBatch, M, N] } },
    ...accumulate(dtype, K, terms, [a, b]) };
}

/** Random Gemm, or (`shipped`) the LFM3 audio connector of the shipped e2e graph: fp16 [T,4608]·[2048,4608]ᵀ and
 * [T,2048]·[2048,2048]ᵀ with bias (alpha = beta = 1), T audio tokens. */
function gemmCase(g, shipped = false) {
  const dtype = shipped ? 'float16' : g.pick(['float16', 'float16', 'float32']);
  const [K, N] = shipped ? g.pick([[4608, 2048], [2048, 2048]]) : [g.pick([768, 256, g.integer(1, 1024)]), g.pick([768, 3, g.integer(1, 512)])];
  const M = shipped ? g.pick([16, 63, 125, 250]) : g.integer(1, 128);
  const transB = shipped ? 1 : g.integer(0, 1), alpha = shipped ? 1 : g.pick([1, 1, 0.5, 2]), beta = shipped ? 1 : g.pick([1, 1, 0.25]);
  const scaleB = dtype === 'float16' ? Math.min(1, 30 / Math.sqrt(K)) : 1;
  const a = stored(dtype, g.values(M * K, dtype, 1)), b = stored(dtype, g.values(K * N, dtype, scaleB)), c = stored(dtype, g.values(N, dtype, 1));
  const terms = [];
  for (let m = 0; m < M; m++) for (let n = 0; n < N; n++) {
    let sum = 0, magnitude = 0;
    for (let k = 0; k < K; k++) { const p = a.exact[m * K + k] * b.exact[transB ? n * K + k : k * N + n]; sum += p; magnitude += Math.abs(p); }
    terms.push([alpha * sum + beta * c.exact[n], Math.abs(alpha) * magnitude + Math.abs(beta * c.exact[n])]);
  }
  return { family: shipped ? 'connector' : 'gemm', label: `${dtype} [${M},${K}]x[${K},${N}] transB ${transB} alpha ${alpha} beta ${beta}`, dtype,
    model: { op: 'Gemm', attributes: { alpha: { float: alpha }, beta: { float: beta }, transB }, inputs: [{ name: 'a', dtype, dims: [M, K], ...a }],
      initializers: [{ name: 'b', dims: transB ? [N, K] : [K, N], ...b }, { name: 'c', dims: [N], ...c }],
      inputOrder: ['a', 'b', 'c'], output: { dtype, dims: [M, N] } }, ...accumulate(dtype, K + 1, terms, [a, b, c]) };
}

function convCase(g) {
  const dtype = g.pick(['float16', 'float16', 'float32']);
  const layout = g.pick(['full', 'pointwise', 'depthwise', 'random']);
  const C = g.pick([64, 256, 768, g.integer(1, 96)]), batch = g.integer(1, 2);
  const kernel = layout === 'pointwise' ? 1 : layout === 'random' ? g.pick([1, 3, 5, 7]) : 5;
  const group = layout === 'depthwise' ? C : 1;
  const O = layout === 'depthwise' ? C : g.pick([C, 2 * C, g.integer(1, 96)]);
  // Bound the float64 reference to ~1e8 multiply-adds per case.
  const L = g.integer(1, Math.max(1, Math.min(200, Math.floor(1e8 / (batch * O * (C / group) * kernel)))));
  const stride = layout === 'random' ? g.pick([1, 1, 2]) : 1, pad = g.pick([(kernel - 1) / 2, (kernel - 1) / 2, 0]);
  const Lout = Math.floor((L + 2 * pad - kernel) / stride) + 1;
  if (Lout < 1) return convCase(g);
  const Cg = C / group, K = Cg * kernel, scaleW = dtype === 'float16' ? Math.min(1, 30 / Math.sqrt(K)) : 1;
  const x = stored(dtype, g.values(batch * C * L, dtype, 1)), w = stored(dtype, g.values(O * Cg * kernel, dtype, scaleW));
  const hasBias = g.uniform(0, 1) < 0.85, bias = stored(dtype, g.values(O, dtype, 1));
  const terms = [];
  for (let n = 0; n < batch; n++) for (let o = 0; o < O; o++) for (let l = 0; l < Lout; l++) {
    let sum = hasBias ? bias.exact[o] : 0, magnitude = Math.abs(sum);
    const firstChannel = Math.floor(o / (O / group)) * Cg;
    for (let c = 0; c < Cg; c++) for (let k = 0; k < kernel; k++) {
      const position = l * stride + k - pad;
      if (position < 0 || position >= L) continue;
      const p = x.exact[(n * C + firstChannel + c) * L + position] * w.exact[(o * Cg + c) * kernel + k];
      sum += p; magnitude += Math.abs(p);
    }
    terms.push([sum, magnitude]);
  }
  return { family: 'conv', label: `${dtype} ${layout} x[${batch},${C},${L}] w[${O},${Cg},${kernel}] group ${group} stride ${stride} pad ${pad}${hasBias ? ' bias' : ''}`, dtype,
    model: { op: 'Conv', attributes: { group, kernel_shape: [kernel], pads: [pad, pad], strides: [stride], dilations: [1] },
      inputs: [{ name: 'x', dtype, dims: [batch, C, L], ...x }],
      initializers: [{ name: 'w', dims: [O, Cg, kernel], ...w }, ...hasBias ? [{ name: 'b', dims: [O], ...bias }] : []],
      inputOrder: ['x', 'w', ...hasBias ? ['b'] : []], output: { dtype, dims: [batch, O, Lout] } }, ...accumulate(dtype, K + 1, terms, [x, w, bias]) };
}

function binaryCase(g) {
  const dtype = g.pick(['float32', 'float32', 'float32', 'float16']), op = g.pick(['Add', 'Sub', 'Mul', 'Div']);
  const shape = Array.from({ length: g.integer(1, 5) }, () => g.pick([1, 2, 3, 4, 5, 8, g.integer(1, 13)]));
  if (g.uniform(0, 1) < 0.2) shape[shape.length - 1] = g.pick([768, 256, 64, 61]);
  const operand = () => {
    const dims = shape.map(d => g.uniform(0, 1) < 0.35 ? 1 : d);
    return dims.slice(g.integer(0, g.uniform(0, 1) < 0.3 ? shape.length : 0));
  };
  const aDims = operand(), bDims = operand(), size = dims => dims.reduce((p, d) => p * d, 1);
  const rank = Math.max(aDims.length, bDims.length), align = dims => [...Array(rank - dims.length).fill(1), ...dims];
  const output = align(aDims).map((d, axis) => Math.max(d, align(bDims)[axis]));
  const scale = dtype === 'float16' ? 100 : g.pick([1, 1e6, 1e-6]);
  const a = stored(dtype, g.values(size(aDims), dtype, scale));
  const bValues = g.values(size(bDims), dtype, scale).map(v => op === 'Div' && Math.abs(v) < 1e-3 * scale ? (v < 0 ? -1 : 1) * scale : v);
  const b = stored(dtype, bValues);
  const total = size(output), reference = new Float64Array(total), tolerance = new Float64Array(total), flush = new Float64Array(total);
  const offset = (dims, index) => {
    let result = 0, stride = 1, rest = index;
    const aligned = [...Array(rank - dims.length).fill(1), ...dims];
    const coordinates = [];
    for (let axis = rank - 1; axis >= 0; axis--) { coordinates[axis] = rest % output[axis]; rest = Math.floor(rest / output[axis]); }
    for (let axis = rank - 1; axis >= 0; axis--) { if (aligned[axis] > 1) result += coordinates[axis] * stride; stride *= aligned[axis]; }
    return result;
  };
  const apply = (x, y) => op === 'Add' ? x + y : op === 'Sub' ? x - y : op === 'Mul' ? x * y : x / y;
  const round = dtype === 'float16' ? v => halfValue(halfBits(v)) : Math.fround;
  const tiny = dtype === 'float16' ? 2 ** -14 : 2 ** -126;
  for (let i = 0; i < total; i++) {
    const x = a.exact[offset(aDims, i)], y = b.exact[offset(bDims, i)], exact = round(apply(x, y));
    reference[i] = exact;
    const ulp = dtype === 'float16' ? ULP_HALF(exact) : 2 ** (Math.max(-149, Math.floor(Math.log2(Math.abs(exact) || 2 ** -149)) - 23));
    tolerance[i] = (op === 'Div' ? 3 : 0) * ulp + (dtype === 'float16' ? ulp : 0);
    // Subnormal inputs or results may flush to zero (WGSL permits it).
    flush[i] = Math.abs(x) < tiny || Math.abs(y) < tiny || Math.abs(exact) < tiny ? round(apply(Math.abs(x) < tiny ? 0 : x, Math.abs(y) < tiny ? 0 : y)) : NaN;
  }
  return { family: 'binary', label: `${dtype} ${op} ${JSON.stringify(aDims)} ${JSON.stringify(bDims)} -> ${JSON.stringify(output)}`, dtype,
    model: { op, inputs: [{ name: 'a', dtype, dims: aDims, ...a }, { name: 'b', dtype, dims: bDims, ...b }], initializers: [],
      inputOrder: ['a', 'b'], output: { dtype, dims: output } }, reference, tolerance, flush };
}

function matmulNBitsCase(g) {
  const dtype = g.pick(['float32', 'float16']), bits = 4, block = g.pick([16, 32, 64, 128]);
  const K = g.pick([block * g.integer(1, 24), g.integer(1, 1024)]), N = g.integer(1, 300), M = g.integer(1, 32);
  const blocks = Math.ceil(K / block), blob = block * bits / 8, zpBytes = Math.ceil(blocks * bits / 8);
  // ORT 1.29 JSEP reads zero points as u32 words: their byte count must be a multiple of 4.
  const zeroPoints = (N * zpBytes) % 4 === 0 && g.uniform(0, 1) < 0.6;
  const a = stored(dtype, g.values(M * K, dtype, 1));
  const zp = stored('uint8', Array.from({ length: N * zpBytes }, () => g.integer(0, 255)));
  const zeroOf = (n, b) => zeroPoints ? (b & 1 ? zp.exact[n * zpBytes + (b >> 1)] >> 4 : zp.exact[n * zpBytes + (b >> 1)] & 15) : 8;
  // Like a quantizer, padding past K holds the block's zero point (a zero weight).
  const nibble = (n, b, j) => b * block + j < K ? g.integer(0, 15) : zeroOf(n, b);
  const qBytes = [];
  for (let n = 0; n < N; n++) for (let b = 0; b < blocks; b++) for (let j = 0; j < block; j += 2) qBytes.push(nibble(n, b, j) | nibble(n, b, j + 1) << 4);
  const q = stored('uint8', qBytes);
  const scales = stored(dtype, Array.from({ length: N * blocks }, () => g.gaussian() * Math.min(0.05, 2 / Math.sqrt(K))));
  const weight = (n, k) => {
    const block_ = Math.floor(k / block), j = k % block, byte = q.exact[(n * blocks + block_) * blob + (j >> 1)];
    const value = j & 1 ? byte >> 4 : byte & 15;
    const zero = zeroOf(n, block_);
    // The kernel dequantizes in the activation type: (q - zero) * scale rounded to fp16 for fp16 activations.
    const w = (value - zero) * scales.exact[n * blocks + block_];
    return dtype === 'float16' ? halfValue(halfBits(w)) : Math.fround(w);
  };
  const terms = [];
  for (let m = 0; m < M; m++) for (let n = 0; n < N; n++) {
    let sum = 0, magnitude = 0;
    for (let k = 0; k < K; k++) { const p = a.exact[m * K + k] * weight(n, k); sum += p; magnitude += Math.abs(p); }
    terms.push([sum, magnitude]);
  }
  return { family: 'matmulnbits', label: `${dtype} [${M},${K}]x[${K},${N}] bits ${bits} block ${block}${zeroPoints ? ' zero points' : ''}`, dtype,
    model: { op: 'MatMulNBits', domain: 'com.microsoft', attributes: { K, N, bits, block_size: block },
      inputs: [{ name: 'a', dtype, dims: [M, K], ...a }],
      initializers: [{ name: 'b', dims: [N, blocks, blob], ...q }, { name: 'scales', dims: [N * blocks], ...scales },
        ...zeroPoints ? [{ name: 'zero_points', dims: [N * zpBytes], ...zp }] : []],
      inputOrder: ['a', 'b', 'scales', ...zeroPoints ? ['zero_points'] : []], output: { dtype, dims: [M, N] } }, ...accumulate(dtype, K, terms) };
}

const FAMILIES = { layernorm: layerNormCase, matmul: matmulCase, gemm: gemmCase, conv: convCase, binary: binaryCase, matmulnbits: matmulNBitsCase,
  connector: g => gemmCase(g, true), naive: g => matmulCase(g, true) };
for (const family of families) if (!FAMILIES[family]) throw new Error(`Unknown family ${family}`);
/** Case `index` of the run: its own seed, so any case regenerates alone. */
function makeCase(index) {
  const seed = (firstSeed * 1_000_003 + index) >>> 0, g = generator(mulberry32(seed));
  return { index, seed, ...FAMILIES[families[index % families.length]](g) };
}

/** Compare GPU output bytes with the reference. */
function compare(spec, bytes) {
  const { dtype } = spec, count = spec.reference.length;
  const values = dtype === 'float16' ? Float64Array.from(new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2), halfValue)
    : Float64Array.from(new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4));
  if (values.length !== count) return { pass: false, reason: `output has ${values.length} elements, expected ${count}` };
  let worst = 0, worstIndex = -1, nonfinite = 0, overflow = 0, failures = 0;
  const max = storageMax(dtype);
  for (let i = 0; i < count; i++) {
    const actual = values[i], expected = spec.reference[i];
    if (Math.abs(expected) > max * (1 + 2 ** -12)) {
      // Out of the storage range: only the sign of an infinite (or saturated) result is defined.
      overflow++;
      if (!(Math.sign(actual) === Math.sign(expected) && Math.abs(actual) >= max)) { failures++; if (worstIndex < 0) worstIndex = i; worst = Infinity; }
      continue;
    }
    if (!Number.isFinite(actual)) { nonfinite++; failures++; worst = Infinity; worstIndex = i; continue; }
    if (spec.flush && actual === spec.flush[i]) continue;
    const ratio = Math.abs(actual - expected) / Math.max(spec.tolerance[i], Number.MIN_VALUE);
    if (Math.abs(actual - expected) > spec.tolerance[i]) failures++;
    if (ratio > worst) { worst = ratio; worstIndex = i; }
  }
  return { pass: failures === 0, failures, nonfinite, overflow, worstRatio: worst, worst: worstIndex < 0 ? null :
    { index: worstIndex, actual: values[worstIndex], expected: spec.reference[worstIndex], tolerance: spec.tolerance[worstIndex] } };
}

// ---------------------------------------------------------------------------------------------- run state
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const sleeper = new Int32Array(new SharedArrayBuffer(4));
function atomic(name, value) {
  const file = path.join(out, name), tmp = `${file}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(value, null, 2));
  for (let attempt = 0; ; attempt++) {
    try { fs.renameSync(tmp, file); return; } catch (error) {
      if (!['EPERM', 'EACCES', 'EBUSY'].includes(error.code) || attempt === 10) throw error;
      Atomics.wait(sleeper, 0, 0, 50 * (attempt + 1));
    }
  }
}
const resultsPath = path.join(out, 'results.jsonl'), stopPath = path.join(out, 'STOP');
const receipts = new Map();
if (fs.existsSync(resultsPath)) for (const line of fs.readFileSync(resultsPath, 'utf8').split('\n')) if (line.trim()) {
  try { const receipt = JSON.parse(line); receipts.set(receipt.index, receipt); } catch { /* a torn final line is redone */ }
}
const started = Date.now();
let phase = 'initializing', current = null, lastActivity = Date.now(), exitCode = null, server, browser;
const tally = () => {
  const byFamily = {};
  for (const receipt of receipts.values()) {
    const entry = byFamily[receipt.family] ??= { cases: 0, passed: 0, failed: 0, errors: 0, elements: 0, overflowElements: 0, worstRatio: 0, programs: {} };
    entry.cases++; entry.elements += receipt.elements ?? 0; entry.overflowElements += receipt.overflow ?? 0;
    if (receipt.error) entry.errors++; else if (receipt.pass) entry.passed++; else entry.failed++;
    if (Number.isFinite(receipt.worstRatio)) entry.worstRatio = Math.max(entry.worstRatio, receipt.worstRatio); else if (receipt.worstRatio !== undefined) entry.worstRatio = Infinity;
    for (const program of receipt.programs ?? []) entry.programs[program] = (entry.programs[program] ?? 0) + 1;
  }
  return byFamily;
};
function event(type, detail = {}) {
  const done = receipts.size, elapsed = (Date.now() - started) / 1000, rate = sessionDone / Math.max(elapsed, 1e-3);
  const value = { at: new Date().toISOString(), type, phase, completed: done, total: cases, current, elapsedSeconds: elapsed,
    casesPerSecond: rate, etaSeconds: rate > 0 ? Math.round((cases - done) / rate) : null, lastActivityAt: new Date(lastActivity).toISOString(),
    stopping: fs.existsSync(stopPath), exitCode, ...detail };
  if (type !== 'heartbeat') { fs.appendFileSync(path.join(out, 'events.jsonl'), `${JSON.stringify(value)}\n`); lastActivity = Date.now(); }
  atomic('status.json', { ...value, families: tally() });
}
let sessionDone = 0;
const heartbeat = setInterval(() => event('heartbeat'), 2000);

try {
  const pageBundle = await build({ ...createOrtJsepBuildOptions(), absWorkingDir: root, entryPoints: [path.join(root, 'scripts/test-webgpu-kernel-stress-page.mjs')],
    bundle: true, platform: 'browser', format: 'esm', target: 'chrome114', write: false, logLevel: 'warning' });
  const pageCode = pageBundle.outputFiles[0].contents;
  const binding = { seed: firstSeed, cases, families, bench: benchRuns, page: hash(pageCode), driver: hash(fs.readFileSync(fileURLToPath(import.meta.url))) };
  const bindingPath = path.join(out, 'binding.json');
  if (fs.existsSync(bindingPath) && JSON.stringify(JSON.parse(fs.readFileSync(bindingPath, 'utf8'))) !== JSON.stringify(binding)) {
    throw new Error('This run directory belongs to another seed/case count/runtime build; use a new --out');
  }
  atomic('binding.json', binding);
  const ortDist = path.dirname(fileURLToPath(import.meta.resolve('onnxruntime-web')));
  const caseFiles = new Map(), outputs = new Map();
  server = http.createServer((request, response) => {
    const url = new URL(request.url, 'http://localhost'), route = url.pathname;
    if (route === '/') { response.setHeader('Content-Type', 'text/html'); response.end('<script type="module" src="/page.js"></script>'); return; }
    if (route === '/page.js') { response.setHeader('Content-Type', 'text/javascript'); response.end(pageCode); return; }
    const ortFile = /^\/ort\/(ort-wasm-simd-threaded\.jsep\.(?:mjs|wasm))$/.exec(route);
    if (ortFile) {
      response.setHeader('Content-Type', ortFile[1].endsWith('.wasm') ? 'application/wasm' : 'text/javascript');
      fs.createReadStream(path.join(ortDist, ortFile[1])).pipe(response); return;
    }
    const caseRoute = /^\/case\/(\d+)\/(model|input\/(\w+)|output)$/.exec(route);
    if (caseRoute && caseRoute[2] === 'output' && request.method === 'POST') {
      const chunks = [];
      request.on('data', chunk => chunks.push(chunk));
      request.on('end', () => { outputs.set(Number(caseRoute[1]), Buffer.concat(chunks)); response.end('ok'); });
      return;
    }
    const files = caseRoute && caseFiles.get(Number(caseRoute[1]));
    const body = files && (caseRoute[2] === 'model' ? files.model : files.inputs.get(caseRoute[3]));
    if (!body) { response.writeHead(404); response.end(); return; }
    response.setHeader('Content-Type', 'application/octet-stream'); response.end(body);
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  browser = await chromium.launch({ channel: 'chromium', executablePath: process.env.BABEL_INFERENCE_BROWSER_EXECUTABLE || chromium.executablePath(), headless: true,
    ignoreDefaultArgs: ['--enable-unsafe-swiftshader'],
    args: ['--enable-unsafe-webgpu', ...process.platform === 'win32' ? ['--use-angle=d3d11'] : process.platform === 'linux' ? ['--use-angle=vulkan', '--enable-features=Vulkan'] : []] });
  let page;
  const openPage = async () => {
    page = await browser.newPage();
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    await page.waitForFunction(() => typeof globalThis.kernelCase === 'function');
  };
  await openPage();
  const adapter = await page.evaluate(() => globalThis.kernelAdapter());
  if (adapter.isFallbackAdapter) throw new Error('WebGPU resolved to a software fallback adapter');
  atomic('adapter.json', { ...adapter, browser: browser.version() });
  event('started', { adapter, resumed: receipts.size });
  for (let index = 0; index < cases; index++) {
    if (fs.existsSync(stopPath)) throw Object.assign(new Error('Stopped between cases'), { stopped: true });
    if (receipts.has(index)) continue;
    const spec = makeCase(index);
    phase = `${spec.family} case`; current = { index, seed: spec.seed, family: spec.family, label: spec.label };
    const model = onnxModel(spec.model);
    caseFiles.set(index, { model, inputs: new Map(spec.model.inputs.map(input => [input.name, input.bytes])) });
    let receipt;
    const timer = setTimeout(() => void page.close(), 120_000);
    try {
      const result = await page.evaluate(([id, inputs, runs]) => globalThis.kernelCase(id, { inputs }, runs),
        [index, spec.model.inputs.map(({ name, dtype, dims }) => ({ name, dtype, dims })), Math.max(1, benchRuns)]);
      const comparison = compare(spec, outputs.get(index));
      receipt = { index, seed: spec.seed, family: spec.family, label: spec.label, elements: spec.reference.length, programs: result.programs,
        gpuMs: benchRuns ? result.timings : undefined, ...comparison };
    } catch (error) {
      receipt = { index, seed: spec.seed, family: spec.family, label: spec.label, error: String(error?.message ?? error).slice(0, 2000), pass: false };
      if (page.isClosed()) await openPage();
    } finally {
      clearTimeout(timer); caseFiles.delete(index); outputs.delete(index);
    }
    receipts.set(index, receipt);
    sessionDone++;
    fs.appendFileSync(resultsPath, `${JSON.stringify(receipt)}\n`);
    if (!receipt.pass) {
      fs.appendFileSync(path.join(out, 'failures.jsonl'), `${JSON.stringify(receipt)}\n`);
      event('case-failed', { receipt });
    }
    if (sessionDone % 25 === 0) {
      const families_ = tally();
      console.log(`${new Date().toISOString()} ${receipts.size}/${cases} ` + Object.entries(families_).map(([name, f]) =>
        `${name} ${f.passed}/${f.cases}${f.failed ? ` FAIL ${f.failed}` : ''}${f.errors ? ` ERR ${f.errors}` : ''} worst ${f.worstRatio.toPrecision(3)}`).join(' | '));
    }
  }
  const summary = { cases: receipts.size, seed: firstSeed, families: tally(), adapter, browser: browser.version(),
    reference: 'float64 on the exact stored inputs; tolerances documented in scripts/test-webgpu-kernel-stress.mjs' };
  atomic('summary.json', summary);
  phase = 'completed'; current = null;
  exitCode = Object.values(summary.families).some(f => f.failed || f.errors) ? 1 : 0;
  event('complete', { summary });
  console.log(JSON.stringify(summary, null, 2));
} catch (error) {
  phase = error.stopped ? 'stopped' : 'failed'; exitCode = error.stopped ? 75 : 2;
  event(phase, { error: String(error?.stack ?? error) });
  console.error(error);
} finally {
  clearInterval(heartbeat);
  if (browser) await browser.close();
  if (server) await new Promise(resolve => server.close(resolve));
  atomic('exit.json', { phase, exitCode, completed: receipts.size, total: cases });
  process.exitCode = exitCode;
}
