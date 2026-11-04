// Single-graph e2e-tag decode: GigaAM-v3 e2e CTC log-probs + angle-span logits of one chunk -> surface text.
// Contract and ground truth: babel_experiment/scripts/e2e_tag_reference.py (sidecar written by export_e2e_tag_webgpu.py).
import { constrainedLabels, e2eGrammar, e2eLintClasses, float16ToFloat32, pathFromLabels, type E2EGrammar, type E2EScores } from './e2e-decoder';
import {
  e2eGroupUnits, e2eRenderSkazUnits, e2eRenderTagged, e2eSpansFromProbs, e2eTokenizer, e2eUnitProbabilities, e2eUnitTexts,
  type E2EAngleSpan, type E2ETokenizer,
} from './e2e-text';
import type { E2ETextResources } from './e2e-numerals';
import { decodeE2ELm, type E2ELanguageModel, type E2ELmSearchParams } from './e2e-lm';

/** Decode/render section of the exported `e2e-tag.json` sidecar. */
export interface E2ETagSidecar {
  schema: 'babel-e2e-tag-webgpu-v1';
  pieces: string[];
  pieceIsWordStart: boolean[];
  specialTokens: string[];
  squareTokens: string[];
  curlyOpeners: string[];
  curlyClose: string;
  skazOpen: string;
  forbiddenTokens: string[];
  blankId: number;
  numClasses: number;
  spaceId: number;
  unkId: number;
  angleClasses: string[];
  angleRenderAttributes: Record<string, string>;
  thresholds: Record<string, number>;
  decodeBias: Record<string, number>;
}

export interface E2ETagConfig {
  tokenizer: E2ETokenizer;
  grammar: E2EGrammar;
  bias: Float32Array;
  vocabularySize: number;
  blankId: number;
  angleClasses: readonly string[];
  angleRenderAttributes: Readonly<Record<string, string>>;
  thresholds: Readonly<Record<string, number>>;
  search?: { lm: E2ELanguageModel; params: E2ELmSearchParams };
}

export function createE2ETagConfig(sidecar: E2ETagSidecar,
  search?: { lm: E2ELanguageModel; params: E2ELmSearchParams }): E2ETagConfig {
  if (sidecar.schema !== 'babel-e2e-tag-webgpu-v1') throw new Error('Unsupported e2e-tag sidecar');
  const size = sidecar.pieces.length + sidecar.specialTokens.length + 1;
  if (size !== sidecar.numClasses || sidecar.blankId !== size - 1) throw new Error('e2e-tag vocabulary layout mismatch');
  const specialId = (token: string): number => {
    const index = sidecar.specialTokens.indexOf(token);
    if (index < 0) throw new Error(`Unknown e2e-tag special token ${token}`);
    return sidecar.pieces.length + index;
  };
  for (const tag of sidecar.angleClasses) {
    if (!Number.isFinite(sidecar.thresholds[tag])) throw new Error(`Missing angle threshold for ${tag}`);
  }
  const bias = new Float32Array(size);
  for (const [token, value] of Object.entries(sidecar.decodeBias)) bias[specialId(token)] = value;
  const tokenizer = e2eTokenizer(sidecar);
  // e2e_constrained.Grammar.for_tokenizer: the lint automaton only for vocabularies with atomic `--` and `...`.
  const lint = sidecar.specialTokens.includes('--') && sidecar.specialTokens.includes('...') ? e2eLintClasses(tokenizer) : undefined;
  return {
    tokenizer,
    grammar: e2eGrammar({
      vocabularySize: size, blank: sidecar.blankId, openId: specialId(sidecar.skazOpen), closeId: specialId(sidecar.curlyClose),
      specialIds: sidecar.specialTokens.map(specialId), forbiddenIds: sidecar.forbiddenTokens.map(specialId), lint,
    }),
    bias, vocabularySize: size, blankId: sidecar.blankId, angleClasses: sidecar.angleClasses,
    angleRenderAttributes: sidecar.angleRenderAttributes, thresholds: sidecar.thresholds, search,
  };
}

export interface E2ETagToken {
  id: number;
  text: string;
  /** Frames [startFrame, endFrame) of the token's CTC emission run. */
  startFrame: number;
  endFrame: number;
}

export interface E2ETagUnit {
  /** Surface unit after SKAZ written-form rendering (angle tags not applied). */
  text: string;
  /** Frames [startFrame, endFrame): first frame of its first token .. last frame of its last token. */
  startFrame: number;
  endFrame: number;
  /** Per angle class mean frame probability, rounded to 4 decimals (float32). */
  angleProbs: number[];
}

export interface E2ETagResult {
  text: string;
  units: E2ETagUnit[];
  spans: E2EAngleSpan[];
  tokens: E2ETagToken[];
  labels: Int32Array;
  lmFallback: boolean;
}

/** Frame angle probabilities: float32(1 / (1 + exp(-logit))) of row-major [T, K] logits. */
export function e2eAngleProbabilities(angleLogits: E2EScores, frames: number, classes: number): Float32Array {
  const count = frames * classes;
  if (angleLogits.length < count) throw new Error('Angle logits shorter than the encoded length');
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const logit = angleLogits instanceof Uint16Array ? float16ToFloat32(angleLogits[i]!) : angleLogits[i]!;
    out[i] = 1 / (1 + Math.exp(-logit));
  }
  return out;
}

/** Decode one chunk from log-probs [T, V] and frame angle probabilities [T, K] (row-major, first `length` frames).
 * `terminal`: the frames are a whole row, whose end must satisfy the terminal-punctuation rule. */
export function decodeE2ETagProbabilities(logProbs: E2EScores, frameProbs: Float32Array, length: number, config: E2ETagConfig,
  resources: E2ETextResources, terminal = false): E2ETagResult {
  const classes = config.angleClasses.length;
  if (frameProbs.length < length * classes) throw new Error('Angle probabilities shorter than the encoded length');
  const decoded = config.search
    ? decodeE2ELm(logProbs, length, config.tokenizer, config.grammar, config.bias, config.search.lm, config.search.params, terminal)
    : { labels: constrainedLabels(logProbs, length, config.grammar, config.bias, terminal), fallback: false };
  const labels = decoded.labels;
  const { ids, runs } = pathFromLabels(labels, config.blankId);
  const groups = e2eGroupUnits(config.tokenizer, ids);
  const rendered = e2eRenderSkazUnits(e2eUnitTexts(config.tokenizer, ids, groups), resources);
  // A SKAZ group of spaces only (`{СКАЗ: }`, which the grammar admits) renders to nothing: it is no unit.
  const kept = rendered.flatMap((text, unit) => text ? [unit] : []);
  const ranges = kept.map(unit => groups[unit]!), texts = kept.map(unit => rendered[unit]!);
  const probs = e2eUnitProbabilities(frameProbs, classes, runs, ranges);
  const spans = ranges.length ? e2eSpansFromProbs(probs, ranges.length, config.angleClasses, config.thresholds) : [];
  return {
    text: e2eRenderTagged(texts, spans, config.angleClasses, config.angleRenderAttributes),
    units: ranges.map(([start, end], unit) => ({
      text: texts[unit]!, startFrame: runs[start]![0], endFrame: runs[end - 1]![1] + 1,
      angleProbs: Array.from(probs.subarray(unit * classes, (unit + 1) * classes)),
    })),
    spans,
    tokens: ids.map((id, index) => ({ id, text: config.tokenizer.strings[id]!, startFrame: runs[index]![0], endFrame: runs[index]![1] + 1 })),
    labels, lmFallback: decoded.fallback,
  };
}

/** Decode one chunk of the e2e-tag graph outputs (`log_probs` [1,T,V], `angle_logits` [1,T,K], `encoded_lengths`). */
export function decodeE2ETagChunk(logProbs: E2EScores, angleLogits: E2EScores, length: number, config: E2ETagConfig,
  resources: E2ETextResources, terminal = false): E2ETagResult {
  return decodeE2ETagProbabilities(logProbs, e2eAngleProbabilities(angleLogits, length, config.angleClasses.length),
    length, config, resources, terminal);
}
