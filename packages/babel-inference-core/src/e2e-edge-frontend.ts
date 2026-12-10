import { float32ToFloat16 } from './audio-dsp';
import { SEGMENTATION_DB_FLOOR, type SegmentationRow } from './e2e-segmentation';

/** Exact FP32 coefficients exported from segmentation_edges.py, not ASR buffers. */
export interface EdgeFrontendCoefficients { hann: ArrayLike<number>; filterbank: ArrayLike<number> }
export interface EdgeMelStatistics { mean: Float32Array; std: Float32Array }
export interface EdgeRequest { row: number; kind: 0 | 1; centre: number }
const f = Math.fround;

/** Decode a cached IEEE-half value; cache/base quantization is part of the Python contract. */
export function edgeHalfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1, exponent = (bits >>> 10) & 31, mantissa = bits & 1023;
  if (exponent === 31) return mantissa ? NaN : sign * Infinity;
  return sign * (exponent ? (1 + mantissa / 1024) * 2 ** (exponent - 15) : mantissa * 2 ** -24);
}

/** Creates a reusable bounded FFT workspace. read(first,count) returns only that
 * chunk's row-major [count,64] log mel, rounded through the accepted FP16 cache.
 * Frame k reads [160k-120,160k+280), with zero exterior padding. */
export function createEdgeMelReader(samples: Float32Array, coefficients: EdgeFrontendCoefficients) {
  if (coefficients.hann.length !== 400 || coefficients.filterbank.length !== 64 * 257) throw new Error('Invalid exported edge coefficients.');
  const frames = Math.ceil(samples.length / 160), real = new Float64Array(512), imaginary = new Float64Array(512);
  const reverse = new Uint16Array(512), cos = new Float64Array(256), sin = new Float64Array(256), power = new Float32Array(257);
  const firstBin = new Uint16Array(64), lastBin = new Uint16Array(64);
  for (let i = 0; i < 512; i++) {
    let value = i, reversed = 0;
    for (let bit = 0; bit < 9; bit++) { reversed = (reversed << 1) | (value & 1); value >>>= 1; }
    reverse[i] = reversed;
  }
  for (let i = 0; i < 256; i++) { cos[i] = Math.cos(2 * Math.PI * i / 512); sin[i] = -Math.sin(2 * Math.PI * i / 512); }
  for (let band = 0; band < 64; band++) {
    firstBin[band] = 257;
    for (let bin = 0; bin < 257; bin++) if (coefficients.filterbank[band * 257 + bin] > 0) {
      firstBin[band] = Math.min(firstBin[band], bin); lastBin[band] = bin + 1;
    }
  }
  return {
    frames,
    read(first: number, count: number): Float32Array {
      if (!Number.isInteger(first) || !Number.isInteger(count) || first < 0 || count < 0 || first + count > frames) throw new Error('Invalid mel frame range.');
      const out = new Float32Array(count * 64);
      for (let frame = first; frame < first + count; frame++) {
        imaginary.fill(0);
        for (let i = 0; i < 512; i++) real[reverse[i]] = i < 400 ? f((samples[frame * 160 - 120 + i] ?? 0) * coefficients.hann[i]) : 0;
        for (let width = 2; width <= 512; width *= 2) {
          const half = width / 2, stride = 512 / width;
          for (let base = 0; base < 512; base += width) for (let j = 0; j < half; j++) {
            const left = base + j, right = left + half, root = j * stride;
            const tr = real[right] * cos[root] - imaginary[right] * sin[root];
            const ti = real[right] * sin[root] + imaginary[right] * cos[root];
            const a = real[left], b = imaginary[left];
            real[left] = a + tr; imaginary[left] = b + ti; real[right] = a - tr; imaginary[right] = b - ti;
          }
        }
        for (let bin = 0; bin < 257; bin++) power[bin] = f(f(f(real[bin]) ** 2) + f(f(imaginary[bin]) ** 2));
        for (let band = 0; band < 64; band++) {
          let sum = 0;
          for (let bin = firstBin[band]; bin < lastBin[band]; bin++) sum = f(sum + f(power[bin] * coefficients.filterbank[band * 257 + bin]));
          out[(frame - first) * 64 + band] = edgeHalfToFloat(float32ToFloat16(f(10 * f(Math.log10(f(sum + 1e-10))))));
        }
      }
      return out;
    }
  };
}

/** Two streaming passes over FP16-rounded mel. NumPy cache builder uses sequential
 * float32 axis=0 sums, population std, then five-decimal JSON stats. Caller schedules
 * chunks/cancellation; no full-track mel/window tensor is required. */
export function createEdgeStatisticsAccumulator(frames: number) {
  const sum = new Float32Array(64), square = new Float32Array(64), mean = new Float32Array(64);
  let meanFrames = 0, varianceFrames = 0, meanReady = false;
  return {
    addMean(chunk: Float32Array): void {
      if (meanReady || chunk.length % 64 || meanFrames + chunk.length / 64 > frames) throw new Error('Invalid mean chunk.');
      for (let i = 0; i < chunk.length; i++) sum[i % 64] = f(sum[i % 64] + chunk[i]);
      meanFrames += chunk.length / 64;
    },
    beginVariance(): void {
      if (meanFrames !== frames || meanReady) throw new Error('Incomplete mean pass.');
      for (let band = 0; band < 64; band++) mean[band] = frames ? f(sum[band] / frames) : 0;
      meanReady = true;
    },
    addVariance(chunk: Float32Array): void {
      if (!meanReady || chunk.length % 64 || varianceFrames + chunk.length / 64 > frames) throw new Error('Invalid variance chunk.');
      for (let i = 0; i < chunk.length; i++) { const band = i % 64, delta = f(chunk[i] - mean[band]); square[band] = f(square[band] + f(delta * delta)); }
      varianceFrames += chunk.length / 64;
    },
    finish(): EdgeMelStatistics {
      if (!meanReady || varianceFrames !== frames) throw new Error('Incomplete statistics.');
      const roundedMean = new Float32Array(64), std = new Float32Array(64);
      for (let band = 0; band < 64; band++) {
        roundedMean[band] = Math.round(mean[band] * 1e5) / 1e5;
        std[band] = Math.max(1e-3, Math.round(f(Math.sqrt(frames ? f(square[band] / frames) : 0)) * 1e5) / 1e5);
      }
      return { mean: roundedMean, std };
    }
  };
}

/** Enumerates candidate edges only, never reference-matched subsets. */
export function* segmentationEdgeRequests(rows: readonly SegmentationRow[]): Generator<EdgeRequest> {
  for (let row = 0; row < rows.length; row++) for (const kind of [0, 1] as const) {
    const value = rows[row][kind] / 0.01, floor = Math.floor(value);
    // Python round: ties to even.
    const centre = value - floor === 0.5 ? floor + (floor % 2) : Math.round(value);
    yield { row, kind, centre };
  }
}

/** Pack a caller-bounded batch [E,61,71]. melFrame supplies cached-half-rounded
 * values for an absolute own-lane frame into the reusable destination.
 * Columns: mel64, own/peer dB2, ZERO probs3, kind1, relative position1.
 * Boundary b==frames is VALID although its input features are exterior padding. */
export function packEdgeWindows(requests: readonly EdgeRequest[], ownDb: Float32Array, otherDb: Float32Array | null,
  stats: EdgeMelStatistics, melFrame: (frame: number, target: Float32Array) => void) {
  if (stats.mean.length !== 64 || stats.std.length !== 64) throw new Error('Invalid lane mel statistics.');
  const data = new Float32Array(requests.length * 61 * 71), valid = new Uint8Array(requests.length * 61);
  const mel = new Float32Array(64), floor = f(SEGMENTATION_DB_FLOOR);
  for (let edge = 0; edge < requests.length; edge++) for (let position = 0; position < 61; position++) {
    const frame = requests[edge].centre - 30 + position, at = (edge * 61 + position) * 71;
    const inside = frame >= 0 && frame < ownDb.length;
    valid[edge * 61 + position] = +(frame >= 0 && frame <= ownDb.length);
    if (inside) {
      melFrame(frame, mel);
      for (let band = 0; band < 64; band++) data[at + band] = edgeHalfToFloat(float32ToFloat16(f(f(mel[band] - stats.mean[band]) / Math.max(f(1e-3), stats.std[band]))));
    }
    data[at + 64] = edgeHalfToFloat(float32ToFloat16(f(f((inside ? ownDb[frame] : floor) + 50) * f(1 / 20))));
    data[at + 65] = edgeHalfToFloat(float32ToFloat16(f(f((inside ? otherDb?.[frame] ?? floor : floor) + 50) * f(1 / 20))));
    data[at + 69] = requests[edge].kind === 0 ? 1 : -1;
    data[at + 70] = (position - 30) / 30;
  }
  return { data, valid };
}

/** Exact 10ms dBFS aligned to [160k, 160(k+1)), zero-padded tail, matching train_vocal_guard.MelDbFrontend. */
export function vocalGuardDbfs(samples: Float32Array): Float32Array {
  const frames = Math.ceil(samples.length / 160);
  const out = new Float32Array(frames);
  for (let frame = 0; frame < frames; frame++) {
    const lo = frame * 160, hi = Math.min(samples.length, lo + 160);
    let sum = 0;
    for (let i = lo; i < hi; i++) sum += samples[i]! * samples[i]!;
    out[frame] = Math.max(-100, 10 * Math.log10(sum / 160 + 1e-10));
  }
  return out;
}

/** Pack a caller-bounded v3 batch [E,101,77] matching scripts/unified_v3/train_edges_v3.build_windows_v3.
 * Columns: mel64, own/peer dB2, segProbs3 (40ms->10ms), ctcAux4 (40ms->10ms), guardProbs2 (10ms), kind1, pos1. */
export function packEdgeWindowsV3(
  requests: readonly EdgeRequest[],
  ownDb: Float32Array,
  otherDb: Float32Array | null,
  segProbs: Float32Array,
  ctcAux: Float32Array,
  guardProbs: Float32Array,
  stats: EdgeMelStatistics,
  melFrame: (frame: number, target: Float32Array) => void
) {
  if (stats.mean.length !== 64 || stats.std.length !== 64) throw new Error('Invalid lane mel statistics.');
  const half = 50, width = 101, channels = 77;
  const data = new Float32Array(requests.length * width * channels), valid = new Uint8Array(requests.length * width);
  const mel = new Float32Array(64), floor = f(SEGMENTATION_DB_FLOOR);
  const padDb = f(f(floor + 50) * f(1 / 20));
  const segFrames = Math.floor(segProbs.length / 3), ctcFrames = Math.floor(ctcAux.length / 4);
  const guardFrames = Math.floor(guardProbs.length / 2);
  for (let edge = 0; edge < requests.length; edge++) {
    const kindVal = requests[edge]!.kind === 0 ? 1 : -1;
    const centre = requests[edge]!.centre;
    for (let position = 0; position < width; position++) {
      const frame = centre - half + position, at = (edge * width + position) * channels;
      const inside = frame >= 0 && frame < ownDb.length;
      valid[edge * width + position] = +(frame >= 0 && frame <= ownDb.length);
      if (inside) {
        melFrame(frame, mel);
        for (let band = 0; band < 64; band++) {
          data[at + band] = f(f(mel[band]! - stats.mean[band]!) / Math.max(f(1e-3), stats.std[band]!));
        }
        data[at + 64] = f(f(ownDb[frame]! + 50) * f(1 / 20));
        data[at + 65] = f(f((otherDb?.[frame] ?? floor) + 50) * f(1 / 20));
        const f40 = frame >> 2;
        if (f40 < segFrames) {
          data[at + 66] = segProbs[f40 * 3]!;
          data[at + 67] = segProbs[f40 * 3 + 1]!;
          data[at + 68] = segProbs[f40 * 3 + 2]!;
        }
        if (f40 < ctcFrames) {
          data[at + 69] = ctcAux[f40 * 4]!;
          data[at + 70] = ctcAux[f40 * 4 + 1]!;
          data[at + 71] = ctcAux[f40 * 4 + 2]!;
          data[at + 72] = ctcAux[f40 * 4 + 3]!;
        }
        if (frame < guardFrames) {
          data[at + 73] = guardProbs[frame * 2]!;
          data[at + 74] = guardProbs[frame * 2 + 1]!;
        }
      } else {
        data[at + 64] = padDb;
        data[at + 65] = padDb;
      }
      data[at + 75] = kindVal;
      data[at + 76] = (position - half) / half;
    }
  }
  return { data, valid };
}

/** Masked softmax uses Python's -1e4 sentinel, then argmax in probability space;
 * 1e-9 ties choose the LOWER middle tied position (not the first). */
export function decodeEdgeLogits(logits: Float32Array, valid: Uint8Array, requests: readonly EdgeRequest[], halfWindow = 30): (number | null)[] {
  const width = 2 * halfWindow + 1;
  if (logits.length !== requests.length * width || valid.length !== logits.length) throw new Error('Edge output shape mismatch.');
  const result: (number | null)[] = [], probs = new Float32Array(width);
  for (let edge = 0; edge < requests.length; edge++) {
    const offset = edge * width;
    let maximum = -Infinity, any = false;
    for (let j = 0; j < width; j++) { maximum = Math.max(maximum, valid[offset + j] ? logits[offset + j] : -1e4); any ||= !!valid[offset + j]; }
    if (!any) { result.push(null); continue; }
    let sum = 0;
    for (let j = 0; j < width; j++) { probs[j] = Math.exp((valid[offset + j] ? logits[offset + j] : -1e4) - maximum); sum += probs[j]; }
    let best = -1;
    for (let j = 0; j < width; j++) { probs[j] = valid[offset + j] ? probs[j] / sum : -1; best = Math.max(best, probs[j]); }
    let ties = 0;
    for (const value of probs) if (value >= best - 1e-9) ties++;
    let rank = Math.floor((ties - 1) / 2), chosen = 0;
    for (let j = 0; j < width; j++) if (probs[j] >= best - 1e-9 && rank-- === 0) { chosen = j; break; }
    result.push(Math.round((requests[edge].centre - halfWindow + chosen) * 1e4) / 1e6);
  }
  return result;
}
