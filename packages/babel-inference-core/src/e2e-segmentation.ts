import { resamplePoly } from './audio-dsp';
import type { MultiPeerMode } from './contracts';
import { float16ToFloat32 } from './e2e-decoder';

/** Inference-only port of segmentation_head.py and segmentation_edges.py (accepted v1).
 * All clocks start at original track time zero. No activity-based admission, labels,
 * encoder inference, or text is involved. Flattened arrays are row-major float32. */
export type SegmentationRow = readonly [number, number];
export const SEGMENTATION_SAMPLE_RATE = 16000;
export const SEGMENTATION_FRAME_SECONDS = 0.04;
export const SEGMENTATION_DB_FLOOR = 20 * Math.log10(1 / 32768);
const f = Math.fround;
const round6 = (x: number) => Math.round(x * 1e6) / 1e6;

/** Channel mean BEFORE resample_poly; never highpass, denoise, trim or gate. */
export function originalSegmentationAudio(channels: readonly Float32Array[], sampleRate: number): Float32Array {
  if (!channels.length) return new Float32Array();
  if (channels.length === 1) return resamplePoly(channels[0], sampleRate, 16000);
  const length = channels[0].length;
  if (channels.some(channel => channel.length !== length)) throw new Error('PCM channels must have equal lengths.');
  const mono = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    let sum = 0;
    for (const channel of channels) sum = f(sum + channel[i]);
    mono[i] = sum / channels.length;
  }
  return resamplePoly(mono, sampleRate, 16000);
}

export function segmentationDbfs(samples: Float32Array): Float32Array {
  const db = new Float32Array(Math.ceil(samples.length / 160));
  for (let frame = 0; frame < db.length; frame++) {
    const lo = frame * 160, hi = Math.min(samples.length, lo + 160);
    let sum = 0;
    for (let i = lo; i < hi; i++) sum += samples[i] ** 2;
    db[frame] = 20 * Math.log10(Math.max(Math.sqrt(sum / (hi - lo)), 1 / 32768));
  }
  return db;
}

/** Missing peer/tail energy is digital-silence dB, NOT zero dB. */
export function segmentationEnergy(own: Float32Array, other: Float32Array | null, frames: number, start = 0): Float32Array {
  const out = new Float32Array(frames * 6), floor = f(SEGMENTATION_DB_FLOOR);
  for (let i = 0; i < frames; i++) {
    let om = -Infinity, pm = -Infinity, os = 0, ps = 0;
    for (let j = 0; j < 4; j++) {
      const index = (start + i) * 4 + j, a = own[index] ?? floor, b = other?.[index] ?? floor;
      om = Math.max(om, a); pm = Math.max(pm, b); os = f(os + a); ps = f(ps + b);
    }
    const oa = f(os / 4), pa = f(ps / 4), at = i * 6;
    out.set([om, oa, pm, pa, f(om - pm), f(oa - pa)], at);
  }
  return out;
}

export interface SegmentationChunk { coreStart: number; coreEnd: number; start: number; end: number; frames: number }
/** Head radius126; default128 context,750 owned frames. Separate from ASR 20s/4s windows. */
export function* segmentationChunks(total: number, core = 750, context = 128): Generator<SegmentationChunk> {
  if (!Number.isInteger(core) || core < 1 || context < 126) throw new Error('Invalid segmentation core/context.');
  for (let coreStart = 0; coreStart < total; coreStart += core) {
    const coreEnd = Math.min(total, coreStart + core);
    yield { coreStart, coreEnd, start: Math.max(0, coreStart - context), end: Math.min(total, coreEnd + context), frames: core + 2 * context };
  }
}

export interface PackedSegmentationChunk<T extends Float32Array | Uint16Array> {
  own: T; other: T; energy: Float32Array; mask: Uint8Array;
}

/** Externally supplied encoder features share absolute 40ms indices; peer may be shorter or absent.
 * mask is an ORT bool-compatible Uint8Array describing OWN valid frames only;
 * absent peer does not mask own speech. Uint16Array inputs preserve raw FP16 bits;
 * Float32Array inputs support reference parity without full-lane conversion. */
export function packSegmentationChunk(own: Uint16Array, other: Uint16Array | null,
  ownDb: Float32Array, otherDb: Float32Array | null, chunk: SegmentationChunk, dim?: number): PackedSegmentationChunk<Uint16Array>;
export function packSegmentationChunk(own: Float32Array, other: Float32Array | null,
  ownDb: Float32Array, otherDb: Float32Array | null, chunk: SegmentationChunk, dim?: number): PackedSegmentationChunk<Float32Array>;
export function packSegmentationChunk(own: Float32Array | Uint16Array, other: Float32Array | Uint16Array | null,
  ownDb: Float32Array, otherDb: Float32Array | null, chunk: SegmentationChunk, dim = 768): PackedSegmentationChunk<Float32Array | Uint16Array> {
  if (other && (own instanceof Uint16Array) !== (other instanceof Uint16Array)) throw new Error('Paired features must share storage dtype.');
  if (own.length % dim || (other && other.length % dim)) throw new Error('Incomplete encoder feature frame.');
  const count = chunk.end - chunk.start;
  if (count < 0 || count > chunk.frames || chunk.end > own.length / dim) throw new Error('Invalid own-lane chunk.');
  const Storage = own instanceof Uint16Array ? Uint16Array : Float32Array;
  const a = new Storage(chunk.frames * dim), b = new Storage(a.length);
  a.set(own.subarray(chunk.start * dim, chunk.end * dim));
  if (other) b.set(other.subarray(chunk.start * dim, Math.min(chunk.end * dim, other.length)));
  const energy = new Float32Array(chunk.frames * 6), mask = new Uint8Array(chunk.frames);
  energy.set(segmentationEnergy(ownDb, otherDb, count, chunk.start)); mask.fill(1, 0, count);
  return { own: a, other: b, energy, mask };
}

/** The peer lane of one own lane: `features` and `db` feed the segmentation head (other_features, other_* energy),
 * `edgeDb` the edge head's peer dB column. */
export interface SegmentationPeer<T extends Float32Array | Uint16Array> { features: T; db: Float32Array; edgeDb: Float32Array }
export interface SegmentationPeerLane<T extends Float32Array | Uint16Array> { features: T; db: Float32Array }

/** The peer of lane `laneIndex`. One or two lanes: the other lane itself (or none), unchanged. Three or more lanes, by
 * the caller's explicit `mode`: 'silent' returns no peer, so each lane is packed exactly as a lane timed alone (zero
 * other_features, digital-silence floor other_* energy and edge peer dB: packSegmentationChunk, segmentationEnergy,
 * packEdgeWindows with a null peer); 'loudest' returns the experimental loudestSegmentationPeer. */
export function segmentationPeer<T extends Float32Array | Uint16Array>(lanes: readonly SegmentationPeerLane<T>[],
  laneIndex: number, frames: number, dim = 768, mode?: MultiPeerMode): SegmentationPeer<T> | null {
  if (lanes.length <= 2) {
    const other = lanes[1 - laneIndex];
    return other ? { features: other.features, db: other.db, edgeDb: other.db } : null;
  }
  if (mode === 'silent') return null;
  if (mode === 'loudest') return loudestSegmentationPeer(lanes.filter((_, index) => index !== laneIndex), frames, dim);
  throw new Error('Three or more speaker lanes need an explicit multi-peer mode.');
}

/** Experimental N >= 3 peer. SegmentationHead v1 reads ONE peer lane; with three or more speakers each lane's peer is
 * synthesized from the other lanes, per 40 ms head frame t (no extra encoder pass: every lane is encoded once):
 * - source: the other lane with the highest other_max energy at t, i.e. the max of its four 10 ms dBFS frames
 *   4t..4t+3 with missing frames at the digital-silence floor (exactly segmentationEnergy's other_max); ties keep
 *   the earliest lane in request order;
 * - other_features[t]: that lane's encoder features at t (zeros past its end, like a shorter pair peer);
 * - peer dB frames 4t..4t+3: that lane's, so other_max, other_mean and both differences are its values;
 * - edge head peer dB column: the max over the other lanes' dB at each 10 ms frame (floor where none has one).
 * `sources[t]` is the index (into `others`) of the lane chosen at t. */
export function loudestSegmentationPeer<T extends Float32Array | Uint16Array>(others: readonly SegmentationPeerLane<T>[],
  frames: number, dim = 768): SegmentationPeer<T> & { sources: Uint8Array } {
  if (others.length < 2 || others.length > 255) throw new Error('The loudest-peer rule needs two or more other lanes.');
  const half = others[0].features instanceof Uint16Array;
  if (others.some(other => (other.features instanceof Uint16Array) !== half || other.features.length % dim)) {
    throw new Error('Peer lanes must share storage dtype and hold whole encoder feature frames.');
  }
  const floor = f(SEGMENTATION_DB_FLOOR), Storage = half ? Uint16Array : Float32Array;
  const features = new Storage(frames * dim) as T, db = new Float32Array(frames * 4), sources = new Uint8Array(frames);
  for (let t = 0; t < frames; t++) {
    let best = 0, loudest = -Infinity;
    for (let lane = 0; lane < others.length; lane++) {
      let max = -Infinity;
      for (let j = 0; j < 4; j++) max = Math.max(max, others[lane].db[t * 4 + j] ?? floor);
      if (max > loudest) { best = lane; loudest = max; }
    }
    const source = others[best];
    sources[t] = best;
    for (let j = 0; j < 4; j++) db[t * 4 + j] = source.db[t * 4 + j] ?? floor;
    if ((t + 1) * dim <= source.features.length) features.set(source.features.subarray(t * dim, (t + 1) * dim), t * dim);
  }
  const edgeDb = new Float32Array(Math.max(...others.map(other => other.db.length))).fill(floor);
  for (const other of others) for (let i = 0; i < other.db.length; i++) edgeDb[i] = Math.max(edgeDb[i], other.db[i]);
  return { features, db, edgeDb, sources };
}

export function segmentationActivityThreshold(db: Float32Array): number {
  if (!db.length) return -60;
  const sorted = db.slice().sort(), position = (db.length - 1) * 0.2, lo = Math.floor(position);
  return Math.min(-36, Math.max(-60, sorted[lo] + (sorted[Math.ceil(position)] - sorted[lo]) * (position - lo) + 8));
}

/** RMS is used ONLY to refine already learned candidates, never to decide their existence. */
export function refineSegmentationRows(rows: readonly SegmentationRow[], db: Float32Array, window = 0.2,
  threshold = segmentationActivityThreshold(db)): SegmentationRow[] {
  if (!db.length || window <= 0) return rows.map(row => [...row]);
  const onsets: number[] = [], offsets: number[] = [];
  for (let i = 0; i < db.length; i++) if (db[i] >= threshold) {
    if (i === 0 || db[i - 1] < threshold) onsets.push(i);
    if (i + 1 === db.length || db[i + 1] < threshold) offsets.push(i + 1);
  }
  const nearest = (values: number[], seconds: number) => {
    const target = seconds / 0.01;
    let best = seconds, distance = Infinity;
    for (const value of values) {
      const delta = Math.abs(value - target);
      if (delta <= window / 0.01 + 1e-9 && delta < distance) {
        best = value * 0.01; distance = delta;
      }
    }
    return best;
  };
  const result: SegmentationRow[] = [];
  for (const [start, end] of rows) {
    let lo = nearest(onsets, start), hi = nearest(offsets, end);
    if (hi <= lo) { lo = start; hi = end; }
    if (result.length && lo < result[result.length - 1][1]) {
      lo = Math.max(start, result[result.length - 1][1]);
      if (hi <= lo) continue;
    }
    result.push([round6(lo), round6(hi)]);
  }
  return result;
}

export interface SegmentationCandidateOptions {
  on?: number;
  off?: number;
  minGapSeconds?: number;
  minRowSeconds?: number;
  refineWindowSeconds?: number;
}

/** Extract 40ms CTC auxiliary posteriors [T, 4] = [p_nonblank, p_tag, p_max_nonblank, norm_entropy]
 * matching scripts/unified_v3/train_seg_v3.py extract_lane_cache. */
export function extractSegmentationCtcAux(
  logProbs: Uint16Array, frames: number, vocabularySize: number, blankId: number, tagTokenIds: ReadonlySet<number>
): Float32Array {
  const out = new Float32Array(frames * 4);
  const invLogV = 1 / Math.max(1e-6, Math.log(Math.max(2, vocabularySize)));
  for (let t = 0; t < frames; t++) {
    const base = t * vocabularySize;
    let pBlank = 0, pTag = 0, pMaxNb = 0, entropy = 0;
    for (let v = 0; v < vocabularySize; v++) {
      const lp = float16ToFloat32(logProbs[base + v]!);
      const p = Math.exp(lp);
      if (v === blankId) pBlank = p;
      else {
        if (p > pMaxNb) pMaxNb = p;
        if (tagTokenIds.has(v)) pTag += p;
      }
      if (p > 0) entropy -= p * lp;
    }
    const at = t * 4;
    out[at] = Math.min(1, Math.max(0, 1 - pBlank));
    out[at + 1] = Math.min(1, Math.max(0, pTag));
    out[at + 2] = Math.min(1, Math.max(0, pMaxNb));
    out[at + 3] = Math.min(1, Math.max(0, entropy * invLogV));
  }
  return out;
}

/** Pool 10ms VocalGuard probabilities [T10, 2] into 40ms [frames40ms, 4] = [mean_v, max_v, mean_f, max_f]
 * matching scripts/unified_v3/train_seg_v3.py pool_guard_40ms. */
export function poolVocalGuardAux(guardProbs10ms: Float32Array, frames40ms: number, start40ms = 0): Float32Array {
  const out = new Float32Array(frames40ms * 4);
  const total10 = Math.floor(guardProbs10ms.length / 2);
  const s10 = start40ms * 4, e10 = Math.min(total10, (start40ms + frames40ms) * 4);
  if (e10 <= s10) return out;
  const avail = e10 - s10, full = Math.floor(avail / 4);
  for (let i = 0; i < full; i++) {
    let sv = 0, mv = -Infinity, sf = 0, mf = -Infinity;
    for (let j = 0; j < 4; j++) {
      const idx = (s10 + i * 4 + j) * 2;
      const pv = guardProbs10ms[idx]!, pf = guardProbs10ms[idx + 1]!;
      sv += pv; if (pv > mv) mv = pv;
      sf += pf; if (pf > mf) mf = pf;
    }
    const at = i * 4;
    out[at] = sv / 4; out[at + 1] = mv; out[at + 2] = sf / 4; out[at + 3] = mf;
  }
  if (full < frames40ms && avail > full * 4) {
    const rem = avail - full * 4;
    let sv = 0, mv = -Infinity, sf = 0, mf = -Infinity;
    for (let j = 0; j < rem; j++) {
      const idx = (s10 + full * 4 + j) * 2;
      const pv = guardProbs10ms[idx]!, pf = guardProbs10ms[idx + 1]!;
      sv += pv; if (pv > mv) mv = pv;
      sf += pf; if (pf > mf) mf = pf;
    }
    const at = full * 4;
    out[at] = sv / rem; out[at + 1] = mv; out[at + 2] = sf / rem; out[at + 3] = mf;
  }
  return out;
}

/** Pack 40ms ctc_aux and guard_aux into [chunk.frames, 4] matching packSegmentationChunk padding. */
export function packSegmentationAuxChunk(ctcAux: Float32Array, guardAux: Float32Array, chunk: SegmentationChunk): {
  ctcAux: Float32Array; guardAux: Float32Array;
} {
  const count = chunk.end - chunk.start;
  const ctc = new Float32Array(chunk.frames * 4), guard = new Float32Array(chunk.frames * 4);
  if (count > 0) {
    ctc.set(ctcAux.subarray(chunk.start * 4, chunk.end * 4));
    guard.set(guardAux.subarray(chunk.start * 4, chunk.end * 4));
  }
  return { ctcAux: ctc, guardAux: guard };
}

/** Locked constrained decoder: defaults match v1 (on .6/off .3, bridge STRICTLY <.3s, min .2s,
 * no boundary-peak splitting, then Pipeline-A +/-200ms refinement). v3 passes on .65/off .35/min_gap .35. */
export function segmentationCandidates(probs: Float32Array, db: Float32Array, options: SegmentationCandidateOptions = {}): SegmentationRow[] {
  if (probs.length % 3) throw new Error('Expected [T,3] sigmoid probabilities.');
  const on = options.on ?? 0.6, off = options.off ?? 0.3;
  const minGap = options.minGapSeconds ?? 0.3, minRow = options.minRowSeconds ?? 0.2;
  const refineWindow = options.refineWindowSeconds ?? 0.2;
  const minFrames = Math.round(minRow / 0.04);
  const runs: [number, number][] = [];
  let start = -1;
  const frames = probs.length / 3;
  for (let i = 0; i <= frames; i++) {
    const p = i === frames ? -Infinity : probs[i * 3];
    if (start < 0 && p >= on) start = i;
    if (start >= 0 && p < off) {
      const previous = runs[runs.length - 1];
      if (previous && (start - previous[1]) * 0.04 < minGap - 1e-9) previous[1] = i;
      else runs.push([start, i]);
      start = -1;
    }
  }
  return refineSegmentationRows(runs.filter(([a, b]) => b - a >= minFrames).map(([a, b]) => [round6(a * 0.04), round6(b * 0.04)]), db, refineWindow);
}

/** Ordinary model edges receive NO padding. Only missing/inverted predictions use
 * Pipeline-A's historical .040/.045 fallback; collisions use its weighted meeting point.
 * Do not clip here: the accepted Python clock permits ceil(N/160)*.01 track tails.
 * Collisions are resolved between neighbouring candidates only, so a row they empty (learned edges of a short
 * candidate can both cross its neighbours') may leave its two neighbours overlapping; the later one then starts
 * where the earlier ends, like refineSegmentationRows. Rows are thus always ordered and disjoint. */
export function assembleSegmentationRows(candidates: readonly SegmentationRow[], starts: readonly (number | null)[],
  ends: readonly (number | null)[], padStart = 0.04, padEnd = 0.045): SegmentationRow[] {
  if (starts.length !== candidates.length || ends.length !== candidates.length) throw new Error('Edge count mismatch.');
  const rows: [number, number][] = candidates.map(([start, end], i) => {
    let lo = Math.max(0, starts[i] ?? start - padStart), hi = ends[i] ?? end + padEnd;
    if (hi <= lo) { lo = Math.max(0, start - padStart); hi = end + padEnd; }
    return [lo, hi];
  });
  for (let i = 0; i + 1 < rows.length; i++) if (rows[i][1] > rows[i + 1][0]) {
    const end = candidates[i][1], start = candidates[i + 1][0], total = padStart + padEnd;
    const point = total <= 0 ? (end + start) / 2 : end + (start - end) * padEnd / total;
    rows[i][1] = rows[i + 1][0] = Math.min(Math.max(point, rows[i + 1][0]), rows[i][1]);
  }
  const result: SegmentationRow[] = [];
  let previousEnd = -Infinity;
  for (const [start, hi] of rows) {
    const lo = Math.max(start, previousEnd);
    if (hi - lo <= 1e-9) continue;
    result.push([round6(lo), round6(hi)]);
    previousEnd = hi;
  }
  return result;
}
