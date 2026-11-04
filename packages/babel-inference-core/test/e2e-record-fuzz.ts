// Seeded fuzz of the e2e decode record pipeline from model outputs to a hydrated lane: random lane audio (any source
// rate) -> segmentation probabilities -> learned edge logits -> learned rows -> per-row CTC timing words and LLM rows
// (pieces, random decoder text, force alignment on random CTC log-probs) -> assembleLane -> JSON -> hydrateE2ETiming.
// Every model output is drawn from the range the graph can produce; any thrown error is a pipeline defect.
// Used by test/e2e-record-fuzz.test.ts (fixed seeds) and scripts/fuzz-e2e-record.ts (long runs).
import { readFileSync } from 'node:fs';
import { assembleLane, createE2EModel, hydrateE2ETiming, llmRowChunk, timingRowChunk, type E2ERecordProvenance } from '../src/e2e-record';
import { float32ToFloat16, resamplePoly } from '../src/audio-dsp';
import { featureFrameCount } from '../src/asr-frontend';
import { createE2ETargetEncoder } from '../src/e2e-encode';
import { assembleSegmentationRows, segmentationCandidates, segmentationDbfs } from '../src/e2e-segmentation';
import { decodeEdgeLogits, packEdgeWindows, segmentationEdgeRequests } from '../src/e2e-edge-frontend';
import { learnedRowSamples, llmPieceAudio, llmRowPieces, rowDecodeWindow, rowFrameSpan, sharedFrameCount, type LearnedRow } from '../src/e2e-shared';
import type { E2ETextResources } from '../src/e2e-numerals';
import type { L0E2EChunk, L0LlmChunk, L0TimingResponse } from '../src/contracts';

const RATE = 16_000, STRIDE = 640, BUNDLE = 'declared-unit-model-bundle', RUNTIME = '5'.repeat(64);
/** Record provenance is opaque to assembly and hydration. */
const PROVENANCE: E2ERecordProvenance = { releaseId: 'fuzz-release', bundleIdentity: BUNDLE, runtimeBuildSha256: RUNTIME,
  applicationSourceSha256: '6'.repeat(64), graphSha256: '1'.repeat(64), ctcDecodeConfigSha256: '2'.repeat(64),
  segmentationSha256: '3'.repeat(64), frontendSha256: '4'.repeat(64) };
const INPUT_AUDIO = { decoder: 'native-wav' as const, decodedSampleRate: RATE, exactNativeRate: true };
const fixture = JSON.parse(readFileSync(new URL('./fixtures/e2e/e2e-tag.json', import.meta.url), 'utf8'));
const document = JSON.parse(readFileSync(new URL('./fixtures/e2e-encode/ctc-targets.json', import.meta.url), 'utf8'));
const geometry = { sample_rate: RATE, frame_stride_samples: STRIDE };
/** The timing bundle (CTC words with angle head) and the LLM bundle's CTC head (target vocabulary, no angle head). */
const ctcModel = createE2EModel({ ...fixture, geometry });
const llmModel = { ...createE2EModel({ ...fixture, specialTokens: document.specialTokens, blankId: document.blankId,
  numClasses: document.numClasses, angleClasses: document.angleClasses,
  thresholds: Object.fromEntries(document.angleClasses.map((tag: string) => [tag, 0.5])), geometry }),
audioEmbeddings: true, targets: createE2ETargetEncoder(document) };
const resources: E2ETextResources = { numeralValues: {}, casefold: {}, morphology: { lookup: () => ({ lemma: '', yoForms: [], dateWord: false }) } };
/** lfm3-text.json: generation cap per decoder run. */
const MAX_NEW_TOKENS = { base: 16, perSecond: 12 };

export type Random = () => number;
/** mulberry32 */
export function seededRandom(seed: number): Random {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const integer = (random: Random, lo: number, hi: number) => lo + Math.floor(random() * (hi - lo + 1));
const pick = <T>(random: Random, values: readonly T[]): T => values[Math.floor(random() * values.length)]!;

/** 16 kHz lane audio: speech-like noise bursts and (digital or low-level) silences; short lanes come from other rates. */
function laneAudio(random: Random): Float32Array {
  const kind = random();
  const seconds = kind < 0.12 ? random() * 0.12 : kind < 0.45 ? random() * 4 : kind < 0.85 ? 4 + random() * 40 : 40 + random() * 60;
  const sourceRate = seconds < 5 ? pick(random, [8000, 11025, 16000, 22050, 44100, 48000]) : RATE;
  const source = new Float32Array(Math.floor(seconds * sourceRate));
  for (let at = 0; at < source.length;) {
    const run = Math.max(1, Math.floor(random() * sourceRate * pick(random, [0.01, 0.2, 1, 4])));
    const amplitude = pick(random, [0, 0, 1e-6, 1e-3, 0.05, 0.3, 1]);
    for (let i = at; i < Math.min(source.length, at + run); i++) source[i] = amplitude * (2 * random() - 1);
    at += run;
  }
  return sourceRate === RATE ? source : resamplePoly(source, sourceRate, RATE);
}

/** Segmentation head sigmoid probabilities [frames, 3]: Markov speech runs with flicker around the thresholds. */
function segmentationProbabilities(random: Random, frames: number): Float32Array {
  const probs = new Float32Array(frames * 3), uniform = random() < 0.15;
  const switchRate = pick(random, [0.002, 0.02, 0.1, 0.4]), flicker = random() * 0.3;
  let speech = random() < 0.5;
  for (let frame = 0; frame < frames; frame++) {
    if (random() < switchRate) speech = !speech;
    for (let channel = 0; channel < 3; channel++) {
      probs[frame * 3 + channel] = uniform ? random() : random() < flicker ? 0.3 + 0.3 * random() : speech ? 0.6 + 0.4 * random() : 0.3 * random();
    }
  }
  return probs;
}

/** Edge head FP32 logits [E, 61]: a peak, ties, or wide-range noise (the runtime rejects only nonfinite logits). */
function edgeLogits(random: Random, edges: number): Float32Array {
  const logits = new Float32Array(edges * 61);
  for (let edge = 0; edge < edges; edge++) {
    const mode = random(), scale = pick(random, [1, 30, 1e4, 1e30]), at = integer(random, 0, 60);
    for (let j = 0; j < 61; j++) {
      logits[edge * 61 + j] = mode < 0.4 ? (j === at ? 10 : random()) : mode < 0.55 ? 0 : mode < 0.65 ? (j === at || j === 60 - at ? 5 : 0)
        : Math.fround(scale * (2 * random() - 1));
    }
  }
  return logits;
}

/** Candidates as refineSegmentationRows may leave them: ordered, disjoint (possibly touching), on the 10 ms clock, as
 * short as one 10 ms frame (refinement moves each edge up to 200 ms to an energy onset/offset). */
function refinedCandidates(random: Random, db: Float32Array, frames: number): Array<[number, number]> {
  const candidates: Array<[number, number]> = [], last = Math.min(db.length, frames * 4);
  for (let at = integer(random, 0, 30); ;) {
    const length = integer(random, 1, random() < 0.5 ? 5 : 300);
    if (at + length > last) return candidates;
    candidates.push([at / 100, (at + length) / 100]);
    at += length + integer(random, 0, random() < 0.5 ? 2 : 80);
  }
}

/** Learned rows of one lane exactly as inferLearnedRows derives them from the two heads' outputs. */
function learnedRows(random: Random, audio: Float32Array): LearnedRow[] {
  const frames = sharedFrameCount(audio.length);
  if (!frames) return [];
  const db = segmentationDbfs(audio);
  const candidates = random() < 0.3 ? refinedCandidates(random, db, frames) : segmentationCandidates(segmentationProbabilities(random, frames), db);
  if (!candidates.length) return [];
  const requests = [...segmentationEdgeRequests(candidates)];
  const { valid } = packEdgeWindows(requests, db, null, { mean: new Float32Array(64), std: new Float32Array(64).fill(1) }, () => undefined);
  const starts: (number | null)[] = new Array(candidates.length).fill(null), ends = starts.slice();
  decodeEdgeLogits(edgeLogits(random, requests.length), valid, requests).forEach((seconds, index) => {
    (requests[index]!.kind === 0 ? starts : ends)[requests[index]!.row] = seconds;
  });
  return learnedRowSamples(assembleSegmentationRows(candidates, starts, ends));
}

/** FP16 log-probs [frames, width] of a CTC head: blank-dominant with token spikes, flat, noise, or saturated. */
function logProbs(random: Random, frames: number, width: number, blank: number): Uint16Array {
  const scores = new Uint16Array(frames * width), mode = random();
  for (let frame = 0; frame < frames; frame++) {
    const spike = random() < 0.3 ? integer(random, 0, width - 1) : blank;
    for (let id = 0; id < width; id++) {
      const value = mode < 0.5 ? (id === spike ? -random() * 0.1 : -5 - 25 * random())
        : mode < 0.6 ? -Math.log(width)
          : mode < 0.85 ? -30 * random()
            : random() < 0.2 ? pick(random, [-65504, -Infinity, -0, -1e-8]) : -100 * random();
      scores[frame * width + id] = float32ToFloat16(value);
    }
  }
  return scores;
}

const WORDS = ['да', 'нет', 'ну', 'вот', 'и', 'я', 'это', 'как', 'что', 'Привет', 'слушай', 'понимаешь', 'ёлки', 'сорок-два',
  'okay', 'drago', 'fruit', 'Hello', '1', '42', '3.14', '1990', '10%', '2/3', '12:30', 'II', '½',
  '.', ',', '?', '!', '...', '…', '--', '-', '"', '«', '»', '(', ')', ':', ';', '"Зачем?"', 'вот--', 'да,', '...и',
  '😀', '中文', 'e\u0301', 'ß', 'İ', 'مرحبا', '\u200d', '\ufffd', 'ﬁ', 'Ⅻ', '\u0000',
  '[смешок]', '[смех]', '[неразборчиво]', '[кашель]', '[неизвестный-звук]', '[', ']', '{СКАЗ: одна}', '{ ИСКАЖ :слово}', '{{комментарий}}',
  '{СКАЗ:', '}', '*', '<смех-в-речи>', '</смех-в-речи>', '<иностранная-речь="EN">', '</иностранная-речь>', '<цитата>', '</цитата>',
  '<подражание>', '<bogus>', '<', '>', '{', '<>', '</>'];
const SEPARATORS = [' ', ' ', ' ', '', '  ', '\u00a0', '\t', '\n'];

/** One decoder run's text (trimmed like Lfm3Decoder.generate): at most the run's generation cap of words. */
function decoderText(random: Random, seconds: number): string {
  if (random() < 0.15) return '';
  const cap = Math.trunc(MAX_NEW_TOKENS.base + MAX_NEW_TOKENS.perSecond * seconds);
  const words = random() < 0.1 ? cap : integer(random, 1, Math.max(1, Math.ceil(cap * random())));
  const repeated = random() < 0.15 ? pick(random, WORDS) : null;
  let text = '';
  for (let i = 0; i < words; i++) text += (i ? pick(random, SEPARATORS) : '') + (repeated ?? pick(random, WORDS));
  return text.trim();
}

/** One defect: the stage that threw, its message, and (for LLM rows) the decoder text that triggered it. */
export interface CaseFailure { stage: string; message: string; text?: string }
export interface CaseResult { samples: number; rows: number; ctcChunks: number; llmChunks: number; llmPieces: number; failures: CaseFailure[] }

async function check(failures: CaseFailure[], stage: string, action: () => unknown | Promise<unknown>, text?: string): Promise<void> {
  try { await action(); } catch (error) {
    failures.push({ stage, message: error instanceof Error ? error.message : String(error), ...text === undefined ? {} : { text } });
  }
}

/** Run one seeded case through both decoders; returns the failures (empty when the record pipeline held). */
export async function runRecordCase(seed: number): Promise<CaseResult> {
  const random = seededRandom(seed), audio = laneAudio(random), frames = sharedFrameCount(audio.length), rows = learnedRows(random, audio);
  const failures: CaseFailure[] = [], result: CaseResult = { samples: audio.length, rows: rows.length, ctcChunks: 0, llmChunks: 0, llmPieces: 0, failures };
  rows.forEach((row, index) => {
    if (!(row.endSample > row.startSample) || index && row.startSample < rows[index - 1]!.endSample) {
      failures.push({ stage: 'learned rows', message: `row ${index + 1} [${row.startSample}, ${row.endSample}) after ${index ? rows[index - 1]!.endSample : 0}` });
    }
  });
  const taskId = `fuzz-${seed}`, pcm = 'a'.repeat(64);
  const windows = rows.map((row, index) => rowDecodeWindow(row, frames, rows[index - 1]?.endSample ?? null, rows[index + 1]?.startSample ?? null));
  const hydrate = (track: L0TimingResponse['tracks'][number], model: typeof ctcModel) => {
    const timing: L0TimingResponse = JSON.parse(JSON.stringify({ taskId, tracks: [track], summary: {}, models: { release: PROVENANCE.releaseId } }));
    const lane = hydrateE2ETiming(timing, model).get('A')!;
    if (lane.units.length !== track.tokens.length) throw new Error('hydrated unit count differs');
  };

  // Timing words (CTC): angle head present or absent.
  const ctc = { frames, logProbs: logProbs(random, frames, ctcModel.config.vocabularySize, ctcModel.config.blankId),
    angleLogits: random() < 0.5 ? null : logProbs(random, frames, ctcModel.config.angleClasses.length, -1) };
  const ctcChunks: Array<L0E2EChunk & { segmentIndex: number }> = [];
  for (const [index, window] of windows.entries()) {
    if (window) await check(failures, 'ctc row', () => ctcChunks.push(timingRowChunk(ctc, rows[index]!, index, window, ctcModel, resources)));
  }
  result.ctcChunks = ctcChunks.length;
  await check(failures, 'ctc lane', async () => {
    const { track } = await assembleLane(taskId, 'A', pcm, rows, ctcChunks, ctcModel, PROVENANCE, INPUT_AUDIO);
    hydrate(track, ctcModel);
  });

  // LLM rows: pieces over the row's lane audio, random decoder text per piece, forced alignment on random CTC scores.
  const llmScores = logProbs(random, frames, llmModel.config.vocabularySize, llmModel.config.blankId);
  const llmChunks: Array<L0LlmChunk & { segmentIndex: number }> = [];
  for (const [index, window] of windows.entries()) {
    if (!window) continue;
    const row = rows[index]!, samples = audio.subarray(row.startSample, row.endSample), texts: string[] = [];
    const pieces: L0LlmChunk['pieces'] = [];
    for (const [start, end] of llmRowPieces(samples, row.endSample - row.startSample, RATE)) {
      result.llmPieces++;
      const input = llmPieceAudio(samples, start, end);
      if (!featureFrameCount(input.length)) failures.push({ stage: 'llm piece', message: `[${start}, ${end}) feeds ${input.length} samples to the ASR frontend` });
      const text = decoderText(random, input.length / RATE);
      if (text) texts.push(text);
      pieces.push({ startSample: row.startSample + start, endSample: row.startSample + end, generatedTokens: integer(random, 0, 300),
        stoppedBy: random() < 0.8 ? 'stop' : 'length' });
    }
    const text = texts.join(' ');
    await check(failures, 'llm row', () => llmChunks.push(llmRowChunk(index, window, rowFrameSpan(row, frames), llmScores,
      text, pieces, llmModel, resources)), text);
  }
  result.llmChunks = llmChunks.length;
  await check(failures, 'llm lane', async () => {
    const { track } = await assembleLane(taskId, 'A', pcm, rows, llmChunks, llmModel, PROVENANCE, INPUT_AUDIO,
      { decodeConfigSha256: '7'.repeat(64) });
    hydrate(track, llmModel);
  });
  return result;
}

/** A failure without its numbers or text: one category per defect. */
export function failureCategory(failure: CaseFailure): string {
  return `${failure.stage}: ${failure.message.replace(/-?\d+(\.\d+)?/g, '#')}`;
}
