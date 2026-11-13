// Persisted e2e decode records: assembly from decoded learned rows, hydration in another worker and row rendering.
// Pure: no ONNX Runtime, no browser extension API. Release provenance is the caller's policy, passed in per record.
import type {
  L0AudioInputProvenance, L0DraftResponse, L0E2EChunk, L0E2ERecord, L0E2EUnit, L0LlmChunk, L0LlmUnit, L0TimingResponse, L0TimingSegment,
  L0TimingToken, L0TimingTrack
} from './contracts';
import { LocalTimingUnavailableError } from './errors';
import { SHARED_FRAME_SAMPLES, ROW_DECODE_MARGIN_FRAMES, rowFrameSpan, type LearnedRow, type RowDecodeWindow } from './e2e-shared';
import { createE2ETagConfig, decodeE2ETagChunk, decodeE2ETagProbabilities, type E2ETagConfig, type E2ETagSidecar } from './e2e-tag';
import type { E2ELanguageModel, E2ELmSearchParams } from './e2e-lm';
import { e2eLlmNumeralText, e2eRenderTagged, e2eSpansFromProbs } from './e2e-text';
import { polishLaneRows, polishRowText, unnecessaryYoText } from './policy/polish';
import type { E2ETargetEncoder } from './e2e-encode';
import { alignE2ELiteral, e2eLiteralRow, e2eLiteralUnitTargets, renderE2ELiteralUnits, type E2ELiteralRow,
  type E2ELiteralVocabulary } from './e2e-literal';
import { float16ToFloat32 } from './e2e-decoder';
import type { E2ETextResources } from './e2e-numerals';

/** Lane audio rate of every record: 16 kHz original-lane PCM. */
export const SAMPLE_RATE = 16_000;
export const E2E_ARCHITECTURE = 'babel-e2e-tag-webgpu-v1';
/** LLM row records (verbatim LFM3 text, CTC forced alignment); CTC records use 'shared-encoder-learned-rows-v1'. */
export const LLM_PIPELINE = 'shared-encoder-learned-rows-llm-v1';

/** Release and build provenance bound into every assembled record; the caller owns the release policy. */
export interface E2ERecordProvenance {
  releaseId: string;
  bundleIdentity: string;
  runtimeBuildSha256: string | undefined;
  applicationSourceSha256: string | undefined;
  graphSha256: string;
  /** e2e/decoder.json of releases that ship the CTC text decoder; a CTC record without it names its decode (`ctcDecode`). */
  ctcDecodeConfigSha256: string | undefined;
  segmentationSha256: string;
  frontendSha256: string;
}
/** The cached per-lane CTC (and angle) scores a timing row decodes from: FP16 bits, [frames, width] row-major. */
export interface LaneScores { frames: number; logProbs: Uint16Array; angleLogits: Uint16Array | null }
/** A requested editor row: its lane (speaker) and interval; rendering re-derives its text from the lane's units. */
export interface E2EDraftRowRequest { rowId: string; speakerKey: string; startSeconds: number | null; endSeconds: number | null }

/** The exported e2e sidecar: decode/render section plus graph and frame geometry. */
export interface E2ERuntimeSidecar extends E2ETagSidecar {
  graphSha256: string;
  graphBytes: number;
  checkpoint: { sha256: string; configSha256: string };
  geometry: { sample_rate: number; frame_stride_samples: number; audio_dim?: number;
    chunking?: { core_samples: number; context_samples: number } };
  io: { inputs: Array<{ name: string; dtype: string; shape: (number | string)[] }>;
    outputs: Array<{ name: string; dtype: string; shape: (number | string)[] }> };
}
/** Decode/render state derived once from the sidecar. */
export interface E2EModel {
  config: E2ETagConfig;
  frameStrideSamples: number;
  /** The encoder graph returns angle-span logits (CTC text decoding needs them). */
  angleLogits?: boolean;
  /** The encoder graph takes audio_token_count and returns the LLM's audio_embeddings. */
  audioEmbeddings?: boolean;
  /** e2e/ctc-targets.json: text -> CTC targets of this graph's CTC head (bundles with an LLM text decoder). */
  targets?: E2ETargetEncoder;
}

export interface DecodedChunk extends L0E2EChunk { segmentIndex: number }
export interface DecodedLlmChunk extends L0LlmChunk { segmentIndex: number }
/** A unit placed on the lane clock; `chunk` identifies its atomic learned-row decode, not an acoustic graph call. */
export interface LaneUnit { unit: L0E2EUnit | L0LlmUnit; chunk: number; startSeconds: number; endSeconds: number }
export interface CachedLane {
  pcmSha256: string;
  units: LaneUnit[];
  /** Half-open unit range [start, end) of each track segment. */
  segmentUnits: Array<[number, number]>;
  /** Chunk index of each track segment, -1 for a segment without a decode. */
  segmentChunks: number[];
  /** LLM lanes: per chunk, the verbatim row and the lane index of its first unit. */
  literal?: Array<{ row: E2ELiteralRow; first: number }>;
  signature: string;
}
/** The record-derived part of a cached lane. */
export type DerivedLane = Pick<CachedLane, 'units' | 'segmentUnits' | 'segmentChunks' | 'literal'>;

/** Sidecar and word-LM search parameters become decode state after geometry validation. */
export function createE2EModel(sidecar: E2ERuntimeSidecar, search?: { lm: E2ELanguageModel; params: E2ELmSearchParams }): E2EModel {
  const stride = sidecar.geometry?.frame_stride_samples;
  if (sidecar.schema !== E2E_ARCHITECTURE || sidecar.geometry?.sample_rate !== SAMPLE_RATE ||
      stride !== SHARED_FRAME_SAMPLES) {
    throw new Error('The e2e-tag sidecar has an unsupported schema or frame geometry.');
  }
  return { config: createE2ETagConfig(sidecar, search), frameStrideSamples: stride };
}

export async function draftRowId(taskId: string, lane: string, pcmSha256: string, startSample: number, endSample: number): Promise<string> {
  const namespace = Uint8Array.of(
    0x54, 0x05, 0x7e, 0x89, 0xdf, 0xb6, 0x5f, 0x31,
    0x92, 0x5d, 0x61, 0x19, 0xe4, 0x8b, 0xda, 0xc4
  );
  const name = new TextEncoder().encode(`${taskId}|${lane}|${pcmSha256}|${startSample}|${endSample}`);
  const input = new Uint8Array(namespace.length + name.length);
  input.set(namespace);
  input.set(name, namespace.length);
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-1', input));
  digest[6] = (digest[6] & 0x0f) | 0x50;
  digest[8] = (digest[8] & 0x3f) | 0x80;
  const hex = Array.from(digest.subarray(0, 16), (byte) => byte.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

/** A learned row's cached CTC/angle frames -> persisted units reproducing the decoder's own rendered text. The frames
 * are a whole row, so the row end must satisfy the grammar's terminal-punctuation rule. Graphs without angle logits
 * decode with zero angle probabilities: words and timings only, no angle spans. */
export function decodeChunkOutputs(logProbs: Uint16Array | Float32Array, angleLogits: Uint16Array | Float32Array | null, length: number,
  model: E2EModel, resources: E2ETextResources): { frames: number; units: L0E2EUnit[] } {
  const result = angleLogits
    ? decodeE2ETagChunk(logProbs, angleLogits, length, model.config, resources, true)
    : decodeE2ETagProbabilities(logProbs, new Float32Array(length * model.config.angleClasses.length), length, model.config, resources, true);
  const units = result.units.map(unit => ({ text: unit.text, startFrame: unit.startFrame, endFrame: unit.endFrame, angleProbs: unit.angleProbs }));
  if (renderUnits(units, model) !== result.text) throw new Error('The e2e-tag unit record does not reproduce the decoded chunk text.');
  return { frames: length, units };
}

/** Angle spans are recomputed from unit probabilities, so any contiguous run of one chunk's units renders exactly. */
export function renderUnits(units: readonly L0E2EUnit[], model: E2EModel): string {
  const { angleClasses, thresholds, angleRenderAttributes } = model.config, classes = angleClasses.length;
  const probs = new Float32Array(units.length * classes);
  units.forEach((unit, index) => probs.set(unit.angleProbs, index * classes));
  return e2eRenderTagged(units.map(unit => unit.text), e2eSpansFromProbs(probs, units.length, angleClasses, thresholds),
    angleClasses, angleRenderAttributes);
}

/** Units [start, end) of a lane: each learned row renders separately, joined by one space. LLM rows render from their
 * verbatim text (renderE2ELiteralUnits), CTC rows from unit texts and angle probabilities. */
export function renderLaneUnits(lane: CachedLane, start: number, end: number, model: E2EModel): string {
  const parts: string[] = [];
  for (let index = start; index < end;) {
    let stop = index + 1;
    const chunk = lane.units[index].chunk;
    while (stop < end && lane.units[stop].chunk === chunk) stop++;
    const literal = lane.literal?.[chunk];
    parts.push(literal ? renderE2ELiteralUnits(literal.row, index - literal.first, stop - literal.first)
      : renderUnits(lane.units.slice(index, stop).map(entry => entry.unit as L0E2EUnit), model));
    index = stop;
  }
  return parts.join(' ');
}

/** One whole learned row; an LLM row is its exact decoder text, even when it holds no alignable unit. */
export function renderLaneSegment(lane: CachedLane, segment: number, model: E2EModel): string {
  if (!lane.literal) return renderLaneUnits(lane, ...lane.segmentUnits[segment]!, model);
  const chunk = lane.segmentChunks[segment]!;
  return chunk < 0 ? '' : lane.literal[chunk]!.row.text;
}

function invalidRecord(reason = 'shape'): never { throw new Error(`Invalid e2e decode record: ${reason}.`); }

function validLlmChunk(chunk: L0LlmChunk): boolean {
  const { pieces, approximateUnits } = chunk;
  return typeof chunk.text === 'string' && (chunk.alignment === 'ctc' || chunk.alignment === 'uniform') &&
    Array.isArray(approximateUnits) && approximateUnits.every((unit, index) => Number.isSafeInteger(unit) && unit >= 0 &&
      unit < chunk.units.length && (index === 0 || unit > approximateUnits[index - 1]!)) &&
    Array.isArray(pieces) && pieces.length > 0 && pieces.every((piece, index) => piece && Number.isSafeInteger(piece.startSample) &&
      Number.isSafeInteger(piece.endSample) && piece.endSample > piece.startSample &&
      piece.startSample === (index ? pieces[index - 1]!.endSample : chunk.startSample) &&
      Number.isSafeInteger(piece.generatedTokens) && piece.generatedTokens >= 0 && (piece.stoppedBy === 'stop' || piece.stoppedBy === 'length')) &&
    pieces[pieces.length - 1]!.endSample === chunk.endSample;
}

/** Units on the lane clock, validated against the record's geometry; segment s owns units [segmentUnits[s]). LLM
 * records keep each row's verbatim text: its units must be exactly the literal parser's surfaces of that text. */
export function deriveLaneUnits(record: L0E2ERecord, segments: readonly L0TimingSegment[], classes: number,
  vocabulary?: E2ELiteralVocabulary): DerivedLane {
  const stride = record.frameStrideSamples, units: LaneUnit[] = [], segmentUnits: Array<[number, number]> = [], segmentChunks: number[] = [];
  const llm = record.pipeline === LLM_PIPELINE, literal: CachedLane['literal'] = llm ? [] : undefined;
  if (!Number.isSafeInteger(stride) || stride <= 0 || !Array.isArray(record.segments) || record.segments.length !== segments.length ||
      llm && !vocabulary) invalidRecord('record geometry');
  let chunkIndex = 0, previousMidpoint = -Infinity;
  (record.segments as Array<{ chunks: Array<L0E2EChunk | L0LlmChunk> }>).forEach((entry, index) => {
    const segment = segments[index], first = units.length;
    let cursor = segment.startSample;
    if (!Array.isArray(entry?.chunks) || entry.chunks.length > 1) invalidRecord(`row ${index + 1} chunk count`);
    segmentChunks.push(entry.chunks.length ? chunkIndex : -1);
    for (const chunk of entry.chunks) {
      if (!chunk || !Number.isSafeInteger(chunk.startSample) || !Number.isSafeInteger(chunk.endSample) || chunk.startSample < cursor ||
          chunk.endSample <= chunk.startSample || chunk.endSample > segment.endSample || !Number.isSafeInteger(chunk.frames) ||
          !Number.isSafeInteger(chunk.frameOriginSample) || chunk.frameOriginSample < 0 || chunk.frameOriginSample % stride !== 0 ||
          chunk.frameOriginSample > chunk.startSample + stride / 2 ||
          chunk.frameOriginSample < chunk.startSample - stride / 2 - ROW_DECODE_MARGIN_FRAMES * stride ||
          chunk.frames < 1 || chunk.frames > Math.ceil((chunk.endSample - chunk.startSample) / stride) + 1 + 2 * ROW_DECODE_MARGIN_FRAMES ||
          !Array.isArray(chunk.units)) invalidRecord(`row ${index + 1} frame geometry`);
      if (llm && !validLlmChunk(chunk as L0LlmChunk)) invalidRecord(`row ${index + 1} LLM pieces`);
      cursor = chunk.endSample;
      let surfaces: string[] | null = null;
      if (literal) {
        const row = e2eLiteralRow((chunk as L0LlmChunk).text, vocabulary!);
        if (row.units.length !== chunk.units.length) {
          invalidRecord(`row ${index + 1} has ${chunk.units.length} timed words but its text parses to ${row.units.length}`);
        }
        literal.push({ row, first: units.length });
        surfaces = row.units.map(unit => unit.surface);
      }
      // An LLM row may hold more units than its window has frames (alignE2ELiteral): those rows' units may be empty.
      const minimumFrames = llm && chunk.units.length > chunk.frames ? 0 : 1;
      let frame = 0;
      chunk.units.forEach((unit, position) => {
        if (!unit || typeof unit.text !== 'string' || !unit.text || !Number.isSafeInteger(unit.startFrame) || !Number.isSafeInteger(unit.endFrame) ||
            unit.startFrame < frame || unit.endFrame < unit.startFrame + minimumFrames || unit.endFrame > chunk.frames) {
          invalidRecord(`row ${index + 1} word ${position + 1} frames ${unit?.startFrame}-${unit?.endFrame} of ${chunk.frames} after ${frame}`);
        }
        if (surfaces ? unit.text !== surfaces[position] : !Array.isArray((unit as L0E2EUnit).angleProbs) ||
            (unit as L0E2EUnit).angleProbs.length !== classes ||
            (unit as L0E2EUnit).angleProbs.some(probability => typeof probability !== 'number' || !(probability >= 0 && probability <= 1))) {
          invalidRecord(`row ${index + 1} word ${position + 1} text differs from its parsed surface`);
        }
        frame = unit.endFrame;
        // Units stay on the row clock: unit spans are clamped into the row, at least one sample wide. A word decoded
        // wholly in a margin (see unitsOwnedByRow) thus becomes an instant at the row edge it precedes or follows;
        // clamping is monotone, so midpoints stay ordered.
        const startSample = Math.min(chunk.endSample - 1, Math.max(chunk.startSample, chunk.frameOriginSample + unit.startFrame * stride));
        const endSample = Math.min(chunk.endSample, Math.max(startSample + 1, chunk.frameOriginSample + unit.endFrame * stride));
        const startSeconds = startSample / SAMPLE_RATE, endSeconds = endSample / SAMPLE_RATE;
        if (!(endSeconds > startSeconds) || (startSeconds + endSeconds) / 2 < previousMidpoint) {
          invalidRecord(`row ${index + 1} word ${position + 1} goes back in time`);
        }
        previousMidpoint = (startSeconds + endSeconds) / 2;
        units.push({ unit, chunk: chunkIndex, startSeconds, endSeconds });
      });
      chunkIndex++;
    }
    segmentUnits.push([first, units.length]);
  });
  return { units, segmentUnits, segmentChunks, literal };
}

export function laneSignature(track: L0TimingTrack): string {
  return JSON.stringify([track.lane, track.pcmSha256, track.sampleRate, track.tokens, track.segments,
    track.e2e?.pipeline, track.e2e?.inputAudio, track.e2e?.frameStrideSamples, track.e2e?.segments]);
}

/** Preserve every learned row, including empty text and edges beyond the final cached frame. `llm` marks LLM rows
 * (pipeline shared-encoder-learned-rows-llm-v1) bound to their text-decoder declaration; `ctcDecode` names a CTC decode
 * other than the bundle's word-LM search (the constrained best path). */
export async function assembleLane(taskId: string, lane: string, pcmSha256: string, segments: readonly LearnedRow[],
  chunks: readonly (DecodedChunk | DecodedLlmChunk)[], model: E2EModel, provenance: E2ERecordProvenance,
  inputAudio: L0AudioInputProvenance, llm?: { decodeConfigSha256: string }, ctcDecode?: string): Promise<{ track: L0TimingTrack; cached: CachedLane }> {
  const trackSegments: L0TimingSegment[] = [], recordSegments: Array<{ chunks: Array<L0E2EChunk | L0LlmChunk> }> = [];
  for (let index = 0; index < segments.length; index++) {
    const owned = chunks.filter(chunk => chunk.segmentIndex === index).map(({ segmentIndex: _segment, ...chunk }) => chunk);
    const { startSample, endSample } = segments[index];
    trackSegments.push({ id: await draftRowId(taskId, lane, pcmSha256, startSample, endSample),
      startSeconds: startSample / SAMPLE_RATE, endSeconds: endSample / SAMPLE_RATE, startSample, endSample, sampleRate: SAMPLE_RATE });
    recordSegments.push({ chunks: owned });
  }
  // CTC records bind e2e/decoder.json; only releases that ship the CTC text decoder (v4g-style) pin it.
  const ctcDecodeConfig = ctcDecode ?? provenance.ctcDecodeConfigSha256;
  const { releaseId, bundleIdentity, runtimeBuildSha256, applicationSourceSha256 } = provenance;
  const e2e = { releaseId, bundleIdentity, runtimeBuildSha256, applicationSourceSha256,
    graphSha256: provenance.graphSha256, decodeConfigSha256: llm?.decodeConfigSha256 ?? ctcDecodeConfig,
    pipeline: llm ? LLM_PIPELINE : 'shared-encoder-learned-rows-v1', segmentationSha256: provenance.segmentationSha256,
    frontendSha256: provenance.frontendSha256, inputAudio,
    frameStrideSamples: model.frameStrideSamples, segments: recordSegments } as L0E2ERecord;
  const derived = deriveLaneUnits(e2e, trackSegments, model.config.angleClasses.length, model.targets?.document);
  const tokens: L0TimingToken[] = derived.units.map((entry, index) => ({ id: `${taskId}:${lane}:${index}`, text: entry.unit.text,
    startSeconds: entry.startSeconds, endSeconds: entry.endSeconds }));
  const track: L0TimingTrack = { lane, pcmSha256, sampleRate: SAMPLE_RATE, tokens, segments: trackSegments, e2e };
  return { track, cached: { pcmSha256, ...derived, signature: laneSignature(track) } };
}

/** A row owns every word decoded in its window (the window never shares a frame with a neighbouring row), so a word
 * whose CTC spike falls in the margin is kept: a spike marks one frame of the word, not its extent, and a row-initial
 * word is often emitted at the first audio frame while the learned start lies a few frames later ("И я считаю" lost
 * its "И"). Punctuation-only units wholly in the margin, and any punctuation-only units before the first word, are
 * dropped: margins often hold the other speaker's bleed or a previous sentence's end, decoded as a stray ". ", ", "
 * or "? ". A row may still open with a continuation ellipsis ("...", "…"). */
export function unitsOwnedByRow(units: readonly L0E2EUnit[], firstFrame: number, ownFirst: number, ownEnd: number): L0E2EUnit[] {
  const word = (unit: L0E2EUnit) => /[\p{L}\p{N}]/u.test(unit.text);
  const owned = units.filter(unit => word(unit) || firstFrame + unit.endFrame > ownFirst && firstFrame + unit.startFrame < ownEnd);
  const firstWord = owned.findIndex(unit => word(unit) || /^(\.\.\.|…)/.test(unit.text));
  return firstWord < 0 ? [] : owned.slice(firstWord);
}

/** One LLM row's record chunk: its verbatim `text`, units force-aligned on the row's decode window of the lane's cached
 * FP16 CTC log-probs; `own` is the row's own frame span on the lane lattice. */
export function llmRowChunk(segmentIndex: number, window: RowDecodeWindow, own: readonly [number, number], logProbs: Uint16Array,
  text: string, pieces: L0LlmChunk['pieces'], model: E2EModel, resources: E2ETextResources): DecodedLlmChunk {
  const { firstFrame, frames, ...clock } = window, width = model.config.vocabularySize, encoder = model.targets!;
  const cached = logProbs.subarray(firstFrame * width, (firstFrame + frames) * width), scores = new Float32Array(cached.length);
  for (let i = 0; i < cached.length; i++) scores[i] = float16ToFloat32(cached[i]!);
  const literal = e2eLiteralRow(text, encoder.document);
  const targets = e2eLiteralUnitTargets(encoder, literal, resources);
  const aligned = alignE2ELiteral(scores, frames, width, model.config.blankId, targets.ids, [own[0] - firstFrame, own[1] - firstFrame]);
  return { segmentIndex, ...clock, frames, text, alignment: aligned.alignment, approximateUnits: targets.approximate, pieces,
    units: literal.units.map((unit, index) => ({ text: unit.surface, startFrame: aligned.frames[index]![0], endFrame: aligned.frames[index]![1] })) };
}

/** Greedy CTC text of the cached frames [first, end) (argmax with the first maximum, repeats collapsed, blanks dropped):
 * the draft source of speculative LLM decoding. */
export function ctcGreedyText(logProbs: Uint16Array, model: E2EModel, first: number, end: number): string {
  const width = model.config.vocabularySize, blank = model.config.blankId, strings = model.targets?.strings;
  if (!strings) throw new Error('Greedy CTC text needs the CTC-target vocabulary.');
  let text = '', previous = -1;
  for (let frame = first; frame < end; frame++) {
    let best = 0, bestValue = -Infinity;
    for (let id = 0, at = frame * width; id < width; id++, at++) {
      const value = float16ToFloat32(logProbs[at]!);
      if (value > bestValue) { bestValue = value; best = id; }
    }
    if (best !== previous && best !== blank) text += strings[best]!;
    previous = best;
  }
  return text;
}

/** One learned row's timing words decoded from its window of the lane's cached CTC (and angle) scores. */
export function timingRowChunk(own: LaneScores, row: LearnedRow, segmentIndex: number,
  window: RowDecodeWindow, model: E2EModel, resources: E2ETextResources): DecodedChunk {
  const width = model.config.vocabularySize, angleClasses = model.config.angleClasses.length, { firstFrame, frames, ...clock } = window;
  const decoded = decodeChunkOutputs(own.logProbs.subarray(firstFrame * width, (firstFrame + frames) * width),
    own.angleLogits?.subarray(firstFrame * angleClasses, (firstFrame + frames) * angleClasses) ?? null, frames, model, resources);
  const [ownFirst, ownEnd] = rowFrameSpan(row, own.frames);
  return { segmentIndex, ...clock, frames: decoded.frames, units: unitsOwnedByRow(decoded.units, firstFrame, ownFirst, ownEnd) };
}

/** Words as Babel's transcript diff counts them: `<…>`, `[…]` and `{…}` spans dropped, punctuation trimmed from word
 * edges, words that trim to nothing dropped (babel_experiment/scripts/score_babel_wer.py `tokens`). */
export function babelWordCount(text: string): number {
  let count = 0;
  for (const word of text.replace(/<[^<>]*>|\[[^\[\]]*\]|\{[^{}]*\}/gu, ' ').split(/\s+/u)) {
    if (word.replace(/^[.,!?;:…"«»()\-–—'“”„]+|[.,!?;:…"«»()\-–—'“”„]+$/gu, '')) count++;
  }
  return count;
}

/** A runaway LLM row (a repetition loop): more words than 1.2x the row's greedy CTC text plus 4. On the 213 reviewed
 * refresh tasks (babel_experiment, 2026-11-10) this held for 8 of 5,849 rows, every one of them a loop. */
export function isRunawayLlmText(llmText: string, ctcGreedy: string): boolean {
  return 5 * babelWordCount(llmText) > 6 * babelWordCount(ctcGreedy) + 20;
}

/** The text stored for one LLM row: the decoder's text under the numeral consistency rule (e2eLlmNumeralText: the digits
 * beside a СКАЗ tag follow its spoken words) and the "Unnecessary ё" linter rule, except that a runaway row is replaced
 * by the row's CTC text as the CTC text model renders a single row (timing words, row polish). Every replacement is
 * counted in `diagnostic` (the pipeline's text-decoder execution diagnostic). */
export function llmRowText(decoded: string, own: LaneScores, row: LearnedRow, segmentIndex: number, window: RowDecodeWindow,
  model: E2EModel, resources: E2ETextResources, diagnostic: { ctcFallbackRows: number } | null): string {
  const [first, end] = rowFrameSpan(row, own.frames);
  if (!isRunawayLlmText(decoded, ctcGreedyText(own.logProbs, model, first, end))) return unnecessaryYoText(e2eLlmNumeralText(decoded, resources));
  if (diagnostic) diagnostic.ctcFallbackRows++;
  return polishRowText(renderUnits(timingRowChunk(own, row, segmentIndex, window, model, resources).units, model));
}

/** Restore a persisted timing response in another worker: every token, segment and row is re-derived from the e2e record.
 * LLM records need the bundle's CTC-target vocabulary to re-derive their units from the verbatim row texts. */
export function hydrateE2ETiming(timing: L0TimingResponse, model: E2EModel): Map<string, CachedLane> {
  const lanes = new Map<string, CachedLane>();
  for (const track of timing.tracks) {
    const record = track.e2e;
    if (lanes.has(track.lane) || track.sampleRate !== SAMPLE_RATE || !record ||
        record.pipeline !== 'shared-encoder-learned-rows-v1' && (record.pipeline !== LLM_PIPELINE || !model.targets) ||
        !record.inputAudio || !['native-wav', 'browser-decoded'].includes(record.inputAudio.decoder) ||
        !Number.isSafeInteger(record.inputAudio.decodedSampleRate) || record.inputAudio.decodedSampleRate <= 0 ||
        record.inputAudio.exactNativeRate !== (record.inputAudio.decoder === 'native-wav') ||
        record.frameStrideSamples !== model.frameStrideSamples || !Array.isArray(track.segments) || !Array.isArray(track.tokens)) {
      throw new LocalTimingUnavailableError(timing.taskId);
    }
    let previousEnd = 0;
    for (const segment of track.segments) {
      if (!segment || typeof segment.id !== 'string' || !segment.id || segment.sampleRate !== SAMPLE_RATE ||
          !Number.isSafeInteger(segment.startSample) || !Number.isSafeInteger(segment.endSample) ||
          segment.startSample < previousEnd || segment.endSample <= segment.startSample ||
          segment.startSeconds !== segment.startSample / SAMPLE_RATE || segment.endSeconds !== segment.endSample / SAMPLE_RATE) {
        throw new LocalTimingUnavailableError(timing.taskId);
      }
      previousEnd = segment.endSample;
    }
    let derived: DerivedLane;
    try { derived = deriveLaneUnits(record, track.segments, model.config.angleClasses.length, model.targets?.document); }
    catch { throw new LocalTimingUnavailableError(timing.taskId); }
    const { units } = derived;
    if (track.tokens.length !== units.length || track.tokens.some((token, index) => token?.id !== `${timing.taskId}:${track.lane}:${index}` ||
        token.text !== units[index].unit.text || token.startSeconds !== units[index].startSeconds || token.endSeconds !== units[index].endSeconds)) {
      throw new LocalTimingUnavailableError(timing.taskId);
    }
    lanes.set(track.lane, { pcmSha256: track.pcmSha256, ...derived, signature: laneSignature(track) });
  }
  return lanes;
}

function firstUnitAtOrAfterMidpoint(units: readonly LaneUnit[], seconds: number): number {
  let left = 0, right = units.length;
  while (left < right) {
    const middle = left + Math.floor((right - left) / 2);
    if ((units[middle].startSeconds + units[middle].endSeconds) / 2 < seconds) left = middle + 1;
    else right = middle;
  }
  return left;
}

/** Re-render the units whose midpoints fall in [startSeconds, endSeconds); tags/SKAZ come from units, never cut strings. */
export function renderLaneInterval(lane: CachedLane, startSeconds: number | null, endSeconds: number | null, model: E2EModel): { text: string; units: number } {
  if (startSeconds === null || endSeconds === null || !Number.isFinite(startSeconds) || !Number.isFinite(endSeconds) || startSeconds < 0 || endSeconds <= startSeconds) {
    throw new Error('Local segment drafting requires finite positive row timestamps.');
  }
  const start = firstUnitAtOrAfterMidpoint(lane.units, startSeconds), end = firstUnitAtOrAfterMidpoint(lane.units, endSeconds);
  return { text: renderLaneUnits(lane, start, end, model), units: end - start };
}

export function renderTimingRows(timing: L0TimingResponse, lanes: ReadonlyMap<string, CachedLane>, model: E2EModel,
  preserveRows?: readonly E2EDraftRowRequest[]): { rows: L0DraftResponse['rows']; units: number } {
  const rows: L0DraftResponse['rows'] = [];
  let units = 0;
  // LLM rows are shown verbatim: the A/B that chose the LLM text decoder was judged on its raw output, so the CTC
  // decoder's row polish (polishRowText / polishLaneRows) never rewrites them.
  if (preserveRows) {
    const rendered = preserveRows.map(row => {
      const lane = lanes.get(row.speakerKey);
      if (!lane) throw new LocalTimingUnavailableError(timing.taskId);
      const result = renderLaneInterval(lane, row.startSeconds, row.endSeconds, model);
      units += result.units;
      return { id: row.rowId, lane: row.speakerKey, startSeconds: row.startSeconds!, endSeconds: row.endSeconds!,
        text: lane.literal ? result.text : polishRowText(result.text) };
    });
    // Continuation rules follow each speaker's own rows in time order; output keeps the requested row order.
    for (const speaker of new Set(rendered.map(row => row.lane))) {
      if (lanes.get(speaker)!.literal) continue;
      const laneRows = rendered.filter(row => row.lane === speaker).sort((left, right) => left.startSeconds - right.startSeconds);
      polishLaneRows(laneRows.map(row => row.text)).forEach((text, index) => { laneRows[index]!.text = text; });
    }
    return { rows: rendered, units };
  }
  for (const track of timing.tracks) {
    const lane = lanes.get(track.lane);
    if (!lane) throw new LocalTimingUnavailableError(timing.taskId);
    const laneRows: L0DraftResponse['rows'] = [];
    track.segments.forEach((segment, index) => {
      const text = renderLaneSegment(lane, index, model);
      // A learned row with no decoded words (silence, bleed, a stray mark) is not an editor row;
      // the timing record still keeps it, and native replacement rejects empty text.
      if (text) laneRows.push({ id: segment.id, lane: track.lane, startSeconds: segment.startSeconds, endSeconds: segment.endSeconds,
        text: lane.literal ? text : polishRowText(text) });
    });
    if (!lane.literal) polishLaneRows(laneRows.map(row => row.text)).forEach((text, index) => { laneRows[index]!.text = text; });
    rows.push(...laneRows);
    units += lane.units.length;
  }
  const laneOrder = new Map(timing.tracks.map((track, index) => [track.lane, index]));
  rows.sort((left, right) => left.startSeconds - right.startSeconds || (laneOrder.get(left.lane) ?? 0) - (laneOrder.get(right.lane) ?? 0) || left.endSeconds - right.endSeconds);
  return { rows, units };
}
