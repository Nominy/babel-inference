import { ASR_N_FFT, featureFrameCount } from './asr-frontend';
import type { EdgeFrontendCoefficients } from './e2e-edge-frontend';

export const SHARED_FRAME_SAMPLES = 640;
export const SHARED_FEATURE_DIM = 768;
export const SHARED_CORE_SAMPLES = 320000;
export const SHARED_CONTEXT_SAMPLES = 64000;
export interface SharedWindow { startSample: number; endSample: number; keepFrom: number; keepTo: number }
export interface LearnedRow { startSample: number; endSample: number }
export interface RowDecodeWindow extends LearnedRow { firstFrame: number; frames: number; frameOriginSample: number }

export function sharedFrameCount(samples: number): number { return Math.ceil(featureFrameCount(samples) / 4); }

/** Every frame is owned once; context starts stay on the training 640-sample lattice. */
export function sharedEncoderWindows(samples: number): SharedWindow[] {
  const total = sharedFrameCount(samples), result: SharedWindow[] = [];
  for (let core = 0; core < samples; core += SHARED_CORE_SAMPLES) {
    const end = Math.min(samples, core + SHARED_CORE_SAMPLES), keepFrom = core / SHARED_FRAME_SAMPLES;
    const keepTo = end === samples ? total : end / SHARED_FRAME_SAMPLES;
    if (keepTo > keepFrom) result.push({ startSample: Math.max(0, core - SHARED_CONTEXT_SAMPLES),
      endSample: Math.min(samples, end + SHARED_CONTEXT_SAMPLES), keepFrom, keepTo });
  }
  return result;
}

/** Frames a row decode may read beyond its learned edges. CTC emits a word's first sound and trailing
 * punctuation a frame or two outside tight learned edges; without this, "Вот." decodes as "от". */
export const ROW_DECODE_MARGIN_FRAMES = 8;

/** The cached frames a learned row owns: [first, end) on the shared lattice. */
export function rowFrameSpan(row: LearnedRow, totalFrames: number): [number, number] {
  return [Math.max(0, Math.ceil(row.startSample / SHARED_FRAME_SAMPLES - 0.5)),
    Math.min(totalFrames, Math.ceil(row.endSample / SHARED_FRAME_SAMPLES - 0.5))];
}

/** Learned rows (seconds, from assembleSegmentationRows: ordered and disjoint) on the 16 kHz sample clock. A row
 * narrower than a sample can round to nothing; it holds no audio and is dropped, so every row is nonempty. */
export function learnedRowSamples(rows: readonly (readonly [number, number])[]): LearnedRow[] {
  return rows.map(([start, end]) => ({ startSample: Math.round(start * 16_000), endSample: Math.round(end * 16_000) }))
    .filter(row => row.endSample > row.startSample);
}

/** One atomic learned-row decode: preserve LM, CTC-collapse and SKAZ state across all cached frames.
 * Alignment bounds its own workspace; memory management must not create text boundaries.
 * The margin only completes units that cross a row edge; callers drop units wholly outside the row. */
export function rowDecodeWindow(row: LearnedRow, totalFrames: number,
  previousEndSample: number | null = null, nextStartSample: number | null = null): RowDecodeWindow | null {
  const [rowFirst, rowEnd] = rowFrameSpan(row, totalFrames);
  if (rowEnd <= rowFirst) return null;
  // Never read past the midpoint to a neighbouring row, so no frame is decoded by two rows.
  const leftLimit = previousEndSample === null ? 0 : Math.round((previousEndSample + row.startSample) / 2 / SHARED_FRAME_SAMPLES);
  const rightLimit = nextStartSample === null ? totalFrames : Math.round((row.endSample + nextStartSample) / 2 / SHARED_FRAME_SAMPLES);
  const first = Math.min(rowFirst, Math.max(0, rowFirst - ROW_DECODE_MARGIN_FRAMES, leftLimit));
  const end = Math.max(rowEnd, Math.min(totalFrames, rowEnd + ROW_DECODE_MARGIN_FRAMES, rightLimit));
  return { ...row, firstFrame: first, frames: end - first, frameOriginSample: first * SHARED_FRAME_SAMPLES };
}

/** The LLM text decoder transcribes rows of at most 20 s (its training clips); longer rows are cut into pieces. */
export const LLM_ROW_MAX_SAMPLES = 20 * 16_000;
/** low_energy_boundaries target: cuts fall within ±2 s of it, so every piece lasts at most 18 s. */
export const LLM_PIECE_TARGET_SECONDS = 16;

/** babel_experiment/scripts/asr_eval.low_energy_boundaries: split long audio near `targetSeconds` at the quietest
 * 120 ms window (mean square) within ±2 s of the target, never before 12 s; the remainder ends the split once it is
 * at most target + 1 s. Returns sample boundaries [0, ..., length]; ties keep the earliest window. */
export function lowEnergyBoundaries(samples: Float32Array, sampleRate: number, targetSeconds: number): number[] {
  const boundaries = [0], target = Math.trunc(targetSeconds * sampleRate), radius = 2 * sampleRate;
  const window = Math.max(1, Math.trunc(0.12 * sampleRate)), step = Math.max(1, Math.floor(window / 2));
  let cursor = 0;
  while (samples.length - cursor > target + sampleRate) {
    const center = cursor + target;
    const left = Math.max(cursor + 12 * sampleRate, center - radius), right = Math.min(samples.length - window, center + radius);
    let cut = left, quietest = Infinity;
    for (let index = left; index <= right; index += step) {
      let energy = 0;
      for (let i = index; i < index + window; i++) energy += samples[i]! * samples[i]!;
      if (energy / window < quietest) { quietest = energy / window; cut = index; }
    }
    boundaries.push(cut);
    cursor = cut;
  }
  boundaries.push(samples.length);
  return boundaries;
}

/** Sample ranges [start, end) of one learned row's LLM decoder runs, relative to the row start. `samples` is the row's
 * available lane audio; a padded row end may pass the end of the lane (`rowSamples` > `samples.length`), and the
 * final run then still ends at the row end, so the runs tile the row exactly. Rows up to `wholeRowSamples` are one run
 * (default: the 20 s piece limit; a bundle whose encoder reads whole rows declares a larger one). */
export function llmRowPieces(samples: Float32Array, rowSamples = samples.length, sampleRate = 16_000,
  wholeRowSamples = LLM_ROW_MAX_SAMPLES): Array<[number, number]> {
  const boundaries = samples.length <= wholeRowSamples ? [0, samples.length] : lowEnergyBoundaries(samples, sampleRate, LLM_PIECE_TARGET_SECONDS);
  boundaries[boundaries.length - 1] = rowSamples;
  return boundaries.slice(1).map((end, index) => [boundaries[index]!, end]);
}

/** The audio of one LLM decoder run [start, end) of a row's available lane audio `samples`, zero-padded to the ASR
 * frontend's one-frame minimum (like the LFM3 processor pads clips shorter than its FFT): a learned row may last a few
 * milliseconds, or start at the lane's last sample. */
export function llmPieceAudio(samples: Float32Array, start: number, end: number): Float32Array {
  const piece = samples.subarray(start, end);
  if (piece.length >= ASR_N_FFT) return piece;
  const padded = new Float32Array(ASR_N_FFT);
  padded.set(piece);
  return padded;
}

type Document = Record<string, unknown>;
function object(value: unknown): Document {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Invalid shared segmentation sidecar object.');
  return value as Document;
}
function expect(value: Document, expected: Document): void {
  for (const [key, item] of Object.entries(expected)) if (JSON.stringify(value[key]) !== JSON.stringify(item)) {
    throw new Error(`Unsupported shared segmentation geometry: ${key}.`);
  }
}
export interface SegmentationDecoderConfig {
  on: number;
  off: number;
  minGapSeconds: number;
  minRowSeconds: number;
  refineWindowSeconds: number;
  halfWindowFrames: number;
  padStartSeconds: number;
  padEndSeconds: number;
}
export interface SegmentationModel {
  schema: 'babel-e2e-segmentation-v1' | 'babel-e2e-segmentation-v3';
  graphs: Record<'segmentation' | 'edges', { bytes: number }> & { vocalGuard?: { bytes: number } };
  decoder: SegmentationDecoderConfig;
  standalone: boolean;
  edge: EdgeFrontendCoefficients;
}

/** Reject unsupported geometry rather than silently approximate it. */
export function parseSegmentationModel(value: Document): SegmentationModel {
  const schema = value.schema;
  if (schema !== 'babel-e2e-segmentation-v1' && schema !== 'babel-e2e-segmentation-v3') {
    throw new Error('Unsupported shared segmentation geometry: schema.');
  }
  const v3 = schema === 'babel-e2e-segmentation-v3';
  expect(object(value.encoderFeatures), { dtype: 'float16', sampleRate: 16000, frameSamples: 640, frameSeconds: 0.04,
    dimension: 768, sampleOrigin: 0, coreSamples: 320000, contextSamples: 64000, windowStartLatticeSamples: 640 });
  if (v3) {
    expect(object(value.rowHead), { architecture: 'SegmentationHead v3', receptiveRadiusFrames: 126,
      inferenceCoreFrames: 750, inferenceContextFrames: 128, probabilityTransform: 'sigmoid', channels: ['inside', 'start', 'end'] });
  } else {
    expect(object(value.rowHead), { architecture: 'SegmentationHead v1', receptiveRadiusFrames: 126,
      inferenceCoreFrames: 750, inferenceContextFrames: 128, probabilityTransform: 'sigmoid', channels: ['inside', 'start', 'end'] });
  }
  expect(object(value.energy), { hopSamples: 160, amplitudeFloor: 1 / 32768, aggregationFrames: 4,
    channels: ['own_max', 'own_mean', 'other_max', 'other_mean', 'own_max-other_max', 'own_mean-other_mean'] });
  const decoder = object(value.decoder);
  const halfWindowFrames = v3 ? 50 : 30;
  expect(decoder, { refineWindowSeconds: 0.2, edgeDecoder: 'argmax', halfWindowFrames, frameSeconds: 0.01,
    fallbackThreshold: 0, ordinaryOutwardPadSeconds: 0, exceptionalFallbackPadStartSeconds: 0.04,
    exceptionalFallbackPadEndSeconds: 0.045, maskLogit: -10000, groundTruthFiltering: false });
  const coarse = object(decoder.coarse);
  if (v3) {
    expect(coarse, { on: 0.65, off: 0.35, min_gap_seconds: 0.35, min_row_seconds: 0.2,
      boundary_peak: null, refine_window_seconds: 0, pad_seconds: 0 });
  } else {
    expect(coarse, { on: 0.6, off: 0.3, min_gap_seconds: 0.3, min_row_seconds: 0.2,
      boundary_peak: null, refine_window_seconds: 0, pad_seconds: 0 });
  }
  const edge = object(value.edgeFrontend);
  expect(edge, { bands: 64, hop: 160, window: 400, windowType: 'hann-symmetric', left: 120, fft: 512,
    fmin: 60, fmax: 7800, powerFloor: 1e-10, sampleRate: 16000, filterbankShape: [64, 257],
    filterbankLayout: 'row-major', cacheDtype: 'float16', inputWindowsFp16Roundtrip: !v3, v1_prob_inputs: v3 });
  expect(object(edge.normalization), { scope: 'per-lane per-band', decimalPlaces: 5, stdFloor: 0.001 });
  const coefficients = (key: string, size: number) => {
    const array = edge[key];
    if (!Array.isArray(array) || array.length !== size || array.some(x => typeof x !== 'number' || !Number.isFinite(x) || x < 0)) {
      throw new Error(`Invalid exact edge frontend ${key}.`);
    }
    return Float32Array.from(array);
  };
  const graphs = {} as SegmentationModel['graphs'];
  const segInputs = v3
    ? [{ name: 'own_features', dtype: 'float16', shape: ['B', 'T', 768] },
       { name: 'other_features', dtype: 'float16', shape: ['B', 'T', 768] },
       { name: 'energy', dtype: 'float32', shape: ['B', 'T', 6] },
       { name: 'ctc_aux', dtype: 'float32', shape: ['B', 'T', 4] },
       { name: 'guard_aux', dtype: 'float32', shape: ['B', 'T', 4] },
       { name: 'valid', dtype: 'bool', shape: ['B', 'T'] }]
    : [{ name: 'own_features', dtype: 'float16', shape: ['B', 'T', 768] },
       { name: 'other_features', dtype: 'float16', shape: ['B', 'T', 768] },
       { name: 'energy', dtype: 'float32', shape: ['B', 'T', 6] },
       { name: 'valid', dtype: 'bool', shape: ['B', 'T'] }];
  const edgeWidth = 2 * halfWindowFrames + 1;
  const edgeChannels = v3 ? 77 : 71;
  const io = {
    segmentation: { inputs: segInputs, outputs: [{ name: 'logits', dtype: 'float32', shape: ['B', 'T', 3] }] },
    edges: { inputs: [{ name: 'windows', dtype: 'float32', shape: ['E', edgeWidth, edgeChannels] }],
      outputs: [{ name: 'logits', dtype: 'float32', shape: ['E', edgeWidth] }] }
  };
  for (const name of ['segmentation', 'edges'] as const) {
    const graph = object(object(value.graphs)[name]);
    expect(graph, { file: `${name}.onnx`, precision: 'float32', inputs: io[name].inputs, outputs: io[name].outputs });
    if (!Number.isSafeInteger(graph.bytes) || (graph.bytes as number) <= 0) {
      throw new Error(`Segmentation graph ${name} has an invalid byte length.`);
    }
    graphs[name] = { bytes: graph.bytes as number };
  }
  if (v3) {
    const guard = object(object(value.graphs).vocalGuard);
    expect(guard, { file: 'vocal-guard.onnx', precision: 'float32',
      inputs: [{ name: 'mel_db', dtype: 'float32', shape: ['B', 'T', 65] }],
      outputs: [{ name: 'logits', dtype: 'float32', shape: ['B', 'T', 2] }] });
    if (!Number.isSafeInteger(guard.bytes) || (guard.bytes as number) <= 0) {
      throw new Error('Segmentation graph vocalGuard has an invalid byte length.');
    }
    graphs.vocalGuard = { bytes: guard.bytes as number };
  }
  return {
    schema,
    graphs,
    decoder: {
      on: coarse.on as number,
      off: coarse.off as number,
      minGapSeconds: coarse.min_gap_seconds as number,
      minRowSeconds: coarse.min_row_seconds as number,
      refineWindowSeconds: decoder.refineWindowSeconds as number,
      halfWindowFrames,
      padStartSeconds: decoder.exceptionalFallbackPadStartSeconds as number,
      padEndSeconds: decoder.exceptionalFallbackPadEndSeconds as number
    },
    standalone: v3 ? value.standalone !== false : false,
    edge: { hann: coefficients('hann', 400), filterbank: coefficients('filterbank', 64 * 257) }
  };
}
