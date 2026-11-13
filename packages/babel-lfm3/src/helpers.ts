// LFM3-Audio text decoder on ONNX Runtime Web 1.30 native WebGPU (npm alias `onnxruntime-web-lfm3`).
// Greedy transcription with the semantics of the PyTorch reference (train_lfm3_connector.Setup.transcribe):
// suppressed ids get -inf, argmax (first maximum), stop after any stop id (not part of ids/text), no repetition
// penalty, max_new_tokens = int(16 + 12 * seconds), text = skip-special decode stripped of surrounding whitespace.
// The pure helpers (assets, prompt layout, audio token count, prefill chunking, argmax, detokenizer) import no ORT.

import { LFM3_MERGES_PATH } from './draft.js';

export const LFM3_TEXT_ASSETS_SCHEMA = 'babel-lfm3-text-assets-v1';
/** Row width of audio_features ([N, 2048] float32, one row per `<|audio|>` placeholder). */
export const LFM3_HIDDEN_SIZE = 2048;
/** Stock decoder guidance: prefill at most this many tokens per run. */
export const LFM3_PREFILL_CHUNK_TOKENS = 1024;

export interface Lfm3TextAssets {
  readonly schema: typeof LFM3_TEXT_ASSETS_SCHEMA;
  readonly systemPrompt: string;
  readonly prompt: { readonly prefix: readonly number[]; readonly audioToken: number; readonly suffix: readonly number[] };
  readonly audioTokens: { readonly sampleRate: number; readonly hop: number; readonly nFft: number; readonly encoderStride: number };
  readonly suppressIds: readonly number[];
  readonly stopIds: readonly number[];
  readonly maxNewTokens: { readonly base: number; readonly perSecond: number };
  readonly vocab: { readonly file: string; readonly count: number; readonly sha256: string };
}

type Document = Record<string, unknown>;
function section(value: unknown, name: string): Document {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(`LFM3 text assets: ${name} must be an object.`);
  return value as Document;
}
function tokenIds(value: unknown, name: string): number[] {
  if (!Array.isArray(value) || !value.every(id => Number.isSafeInteger(id) && id >= 0)) throw new Error(`LFM3 text assets: ${name} must be token ids.`);
  return [...value as number[]];
}
function positive(value: unknown, name: string): number {
  if (!Number.isSafeInteger(value) || (value as number) <= 0) throw new Error(`LFM3 text assets: ${name} must be a positive integer.`);
  return value as number;
}
function finite(value: unknown, name: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) throw new Error(`LFM3 text assets: ${name} must be a non-negative number.`);
  return value;
}

/** Validates lfm3-text.json (built by babel_experiment/scripts/export_lfm3_text_assets.py). */
export function parseLfm3TextAssets(value: unknown): Lfm3TextAssets {
  const document = section(value, 'document');
  if (document.schema !== LFM3_TEXT_ASSETS_SCHEMA) throw new Error(`LFM3 text assets: expected schema ${LFM3_TEXT_ASSETS_SCHEMA}.`);
  const prompt = section(document.prompt, 'prompt'), audioTokens = section(document.audioTokens, 'audioTokens');
  const maxNewTokens = section(document.maxNewTokens, 'maxNewTokens'), vocab = section(document.vocab, 'vocab');
  if (typeof document.systemPrompt !== 'string' || typeof vocab.file !== 'string' ||
      typeof vocab.sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(vocab.sha256)) throw new Error('LFM3 text assets: malformed prompt/vocab metadata.');
  const audioToken = tokenIds([prompt.audioToken], 'prompt.audioToken')[0];
  const stopIds = tokenIds(document.stopIds, 'stopIds');
  if (stopIds.length === 0) throw new Error('LFM3 text assets: stopIds must not be empty.');
  return Object.freeze({
    schema: LFM3_TEXT_ASSETS_SCHEMA, systemPrompt: document.systemPrompt,
    prompt: Object.freeze({ prefix: Object.freeze(tokenIds(prompt.prefix, 'prompt.prefix')), audioToken,
      suffix: Object.freeze(tokenIds(prompt.suffix, 'prompt.suffix')) }),
    audioTokens: Object.freeze({ sampleRate: positive(audioTokens.sampleRate, 'audioTokens.sampleRate'), hop: positive(audioTokens.hop, 'audioTokens.hop'),
      nFft: positive(audioTokens.nFft, 'audioTokens.nFft'), encoderStride: positive(audioTokens.encoderStride, 'audioTokens.encoderStride') }),
    suppressIds: Object.freeze(tokenIds(document.suppressIds, 'suppressIds')), stopIds: Object.freeze(stopIds),
    maxNewTokens: Object.freeze({ base: finite(maxNewTokens.base, 'maxNewTokens.base'), perSecond: finite(maxNewTokens.perSecond, 'maxNewTokens.perSecond') }),
    vocab: Object.freeze({ file: vocab.file, count: positive(vocab.count, 'vocab.count'), sha256: vocab.sha256 })
  });
}

/** Bundle file declaring the LFM3 text decoder; its presence makes a bundle an LLM-text bundle. */
export const LFM3_TEXT_DECODER_PATH = 'e2e/text-decoder.json';
export const LFM3_TEXT_DECODER_SCHEMA = 'babel-lfm3-text-decoder-v1';
/** Optional LLM-only encoder: the shared e2e graph with replaced weights (same layout and I/O), shipped as a byte patch of
 * the shared graph. When declared, LLM audio embeddings come from the patched graph while segmentation, edges and CTC
 * timing keep the shared graph. LFM3_LLM_ENCODER_GRAPH_PATH names the patched graph (placement policy, diagnostics); it
 * is not a bundle file. */
export const LFM3_LLM_ENCODER_GRAPH_PATH = 'e2e/llm-encoder.fp16.onnx';
export const LFM3_LLM_ENCODER_SIDECAR_PATH = 'e2e/llm-encoder.json';
export const LFM3_LLM_ENCODER_PATCH_PATH = 'e2e/llm-encoder.patch.bin';
export const LFM3_LLM_ENCODER_PATCH_INDEX_PATH = 'e2e/llm-encoder.patch.json';
export const LFM3_GRAPH_PATCH_SCHEMA = 'babel-graph-byte-patch-v1';
/** Longest row an encoder may read whole: GigaAM's rotary table holds 5,000 frames (200 s); keep a margin. */
export const LFM3_MAX_WHOLE_ROW_SECONDS = 190;

export interface Lfm3TextDecoderDeclaration {
  /** The bundle's default row-text decoder ('ctc' keeps the e2e-tag CTC + word-LM text unless the user picks LLM). */
  readonly default: 'llm' | 'ctc';
  /** Decoder graph precision (fp16, q8f16, ...), reported in model summaries. */
  readonly precision: string;
  readonly textAssets: string;
  readonly vocab: string;
  readonly graph: string;
  /** External initializer files: `path` as the graph records it (a file name), `file` the bundle path. */
  readonly externalData: readonly { readonly path: string; readonly file: string }[];
  /** Largest decoder initializer in bytes: the single WebGPU buffer/storage binding the adapter must allow. */
  readonly requiredBufferBytes: number;
  /** LLM-only encoder patch, its index and sidecar; absent = the shared e2e graph supplies the audio embeddings. */
  readonly encoder?: { readonly patch: string; readonly patchIndex: string; readonly sidecar: string };
  /** Rows up to this length run through the LLM whole; absent = the 20 s piece limit. */
  readonly wholeRowMaxSeconds?: number;
  /** Lossless speculative decoding with CTC-text drafts (lfm3-merges.bin tokenizes them); absent = token-by-token. */
  readonly speculative?: { readonly merges: string; readonly maxDraftTokens: number; readonly maxRunTokens: number };
  /** The decoder was trained to read the row's CTC text: the user turn carries `label` + that text (NFKC, single
   * spaces) after the audio. Needs `speculative` (its merge table tokenizes the text; a table with every tokenizer
   * merge keeps Latin words exact). Absent = audio only. */
  readonly ctcHint?: { readonly label: string };
  /** Static KV geometry of the graph-capture decoder graph: global-attention caches hold `maxPositions` positions,
   * sliding-window layers a ring of `localWindow` slots (the window size baked into the graph). */
  readonly staticKv: Lfm3StaticKv;
}

export interface Lfm3StaticKv { readonly maxPositions: number; readonly localWindow: number }

/** Validates e2e/text-decoder.json: `{ schema, default, llm: { precision, textAssets, vocab, graph, externalData,
 * staticKv: { maxPositions (256-16384), localWindow (1-maxPositions) }, [encoder: { patch, patchIndex, sidecar }],
 * [wholeRowMaxSeconds], [speculative: { merges, maxDraftTokens (1-64), maxRunTokens (2-65) }],
 * [ctcHint: { label (1-64 characters) }, only with speculative] } }`; every named file must be a bundle file
 * (`files`: manifest paths, already validated as safe). */
export function parseLfm3TextDecoderDeclaration(value: unknown, files: ReadonlySet<string>): Lfm3TextDecoderDeclaration {
  const document = section(value, LFM3_TEXT_DECODER_PATH), llm = section(document.llm, `${LFM3_TEXT_DECODER_PATH} llm`);
  const bundled = (file: unknown): file is string => typeof file === 'string' && files.has(file);
  const externalData = Array.isArray(llm.externalData) ? llm.externalData.map(item => section(item, 'externalData item')) : null;
  const encoder = llm.encoder === undefined ? undefined : section(llm.encoder, `${LFM3_TEXT_DECODER_PATH} llm.encoder`);
  const wholeRow = llm.wholeRowMaxSeconds;
  const speculative = llm.speculative === undefined ? undefined : section(llm.speculative, `${LFM3_TEXT_DECODER_PATH} llm.speculative`);
  const staticKv = section(llm.staticKv, `${LFM3_TEXT_DECODER_PATH} llm.staticKv`);
  const ctcHint = llm.ctcHint === undefined ? undefined : section(llm.ctcHint, `${LFM3_TEXT_DECODER_PATH} llm.ctcHint`);
  const bounded = (value: unknown, max: number) => Number.isSafeInteger(value) && (value as number) >= 1 && (value as number) <= max;
  if (document.schema !== LFM3_TEXT_DECODER_SCHEMA || (document.default !== 'llm' && document.default !== 'ctc') ||
      typeof llm.precision !== 'string' || !llm.precision || !bundled(llm.textAssets) || !bundled(llm.vocab) || !bundled(llm.graph) ||
      !Number.isSafeInteger(llm.requiredBufferBytes) || (llm.requiredBufferBytes as number) <= 0 ||
      !externalData || externalData.some(item => typeof item.path !== 'string' || !/^[^\\/]+$/.test(item.path) || !bundled(item.file)) ||
      !bounded(staticKv.maxPositions, 16384) || (staticKv.maxPositions as number) < 256 ||
      !bounded(staticKv.localWindow, staticKv.maxPositions as number) ||
      (encoder && (encoder.patch !== LFM3_LLM_ENCODER_PATCH_PATH || encoder.patchIndex !== LFM3_LLM_ENCODER_PATCH_INDEX_PATH ||
        encoder.sidecar !== LFM3_LLM_ENCODER_SIDECAR_PATH || !bundled(encoder.patch) || !bundled(encoder.patchIndex) ||
        !bundled(encoder.sidecar))) ||
      (wholeRow !== undefined && (typeof wholeRow !== 'number' || !Number.isFinite(wholeRow) || wholeRow <= 20 ||
        wholeRow > LFM3_MAX_WHOLE_ROW_SECONDS)) ||
      (speculative && (speculative.merges !== LFM3_MERGES_PATH || !bundled(speculative.merges) ||
        !bounded(speculative.maxDraftTokens, 64) || !bounded(speculative.maxRunTokens, 65) || speculative.maxRunTokens === 1)) ||
      (ctcHint && (!speculative || typeof ctcHint.label !== 'string' || !ctcHint.label || ctcHint.label.length > 64))) {
    throw new Error(`${LFM3_TEXT_DECODER_PATH} is unsupported or names files missing from the model bundle.`);
  }
  return Object.freeze({ default: document.default, precision: llm.precision, textAssets: llm.textAssets, vocab: llm.vocab, graph: llm.graph,
    requiredBufferBytes: llm.requiredBufferBytes as number,
    externalData: Object.freeze(externalData.map(item => Object.freeze({ path: item.path as string, file: item.file as string }))),
    staticKv: Object.freeze({ maxPositions: staticKv.maxPositions as number, localWindow: staticKv.localWindow as number }),
    ...encoder ? { encoder: Object.freeze({ patch: encoder.patch as string, patchIndex: encoder.patchIndex as string,
      sidecar: encoder.sidecar as string }) } : {},
    ...wholeRow !== undefined ? { wholeRowMaxSeconds: wholeRow as number } : {},
    ...speculative ? { speculative: Object.freeze({ merges: speculative.merges as string, maxDraftTokens: speculative.maxDraftTokens as number,
      maxRunTokens: speculative.maxRunTokens as number }) } : {},
    ...ctcHint ? { ctcHint: Object.freeze({ label: ctcHint.label as string }) } : {} });
}

export interface Lfm3GraphPatchIndex {
  readonly baseSha256: string;
  readonly baseBytes: number;
  readonly resultSha256: string;
  readonly resultBytes: number;
  readonly patchBytes: number;
  /** [offset, length] byte ranges of the base replaced, in order, by consecutive slices of the patch file. */
  readonly ranges: readonly (readonly [number, number])[];
}

/** Validates a graph byte patch index (babel_experiment/scripts/make_graph_patch.py): same-size graphs, ascending
 * non-overlapping in-bounds ranges whose lengths sum to the patch size. */
export function parseLfm3GraphPatchIndex(value: unknown): Lfm3GraphPatchIndex {
  const document = section(value, 'graph patch index'), sha = /^[0-9a-f]{64}$/;
  const ranges = Array.isArray(document.ranges) ? document.ranges : null;
  const baseBytes = positive(document.baseBytes, 'graph patch baseBytes'), patchBytes = positive(document.patchBytes, 'graph patch patchBytes');
  let end = 0, total = 0;
  const valid = document.schema === LFM3_GRAPH_PATCH_SCHEMA && typeof document.baseSha256 === 'string' && sha.test(document.baseSha256) &&
    typeof document.resultSha256 === 'string' && sha.test(document.resultSha256) && document.resultBytes === baseBytes && ranges !== null &&
    ranges.length > 0 && ranges.every(range => {
      if (!Array.isArray(range) || range.length !== 2 || !Number.isSafeInteger(range[0]) || !Number.isSafeInteger(range[1])) return false;
      const [offset, length] = range as [number, number];
      if (offset < end || length <= 0 || offset + length > baseBytes) return false;
      end = offset + length; total += length;
      return true;
    }) && total === patchBytes;
  if (!valid) throw new Error('LFM3 graph patch index is unsupported or inconsistent.');
  return Object.freeze({ baseSha256: document.baseSha256 as string, baseBytes, resultSha256: document.resultSha256 as string,
    resultBytes: baseBytes, patchBytes, ranges: Object.freeze((ranges as [number, number][]).map(([o, n]) => Object.freeze([o, n] as const))) });
}

/** A new buffer: `base` with the index's ranges replaced by consecutive patch bytes. Neither input is modified. */
export function applyLfm3GraphPatch(base: ArrayBuffer, index: Lfm3GraphPatchIndex, patch: ArrayBuffer): ArrayBuffer {
  if (base.byteLength !== index.baseBytes || patch.byteLength !== index.patchBytes) {
    throw new Error('LFM3 graph patch does not match its base graph or patch file size.');
  }
  const result = new Uint8Array(index.resultBytes), source = new Uint8Array(patch);
  result.set(new Uint8Array(base));
  let cursor = 0;
  for (const [offset, length] of index.ranges) {
    result.set(source.subarray(cursor, cursor + length), offset);
    cursor += length;
  }
  return result.buffer;
}

/** Number of `<|audio|>` placeholders the HF processor emits for a clip: ceil(frames / stride), where
 * frames = 1 + (padded - nFft) // hop and padded rounds samples up to whole hops past nFft (minimum nFft). */
export function lfm3AudioTokenCount(assets: Lfm3TextAssets, samples: number): number {
  if (!Number.isSafeInteger(samples) || samples < 1) throw new RangeError('LFM3 audio token count needs a positive sample count.');
  const { hop, nFft, encoderStride } = assets.audioTokens;
  const padded = samples < nFft ? nFft : samples + (hop - (samples - nFft) % hop) % hop;
  const frames = 1 + Math.floor((padded - nFft) / hop);
  return Math.ceil(frames / encoderStride);
}

/** Prompt ids for N audio rows: prefix + N x audioToken + hint + suffix (literal ASR prompt, generation prompt
 * appended). `hint`: token ids of a text item after the audio in the user turn (the HF chat template puts it there
 * with nothing in between); empty = audio only. */
export function lfm3PromptIds(assets: Lfm3TextAssets, audioTokens: number, hint: readonly number[] = []): number[] {
  if (!Number.isSafeInteger(audioTokens) || audioTokens < 1) throw new RangeError('LFM3 prompt needs at least one audio token.');
  const { prefix, audioToken, suffix } = assets.prompt;
  if (hint.some(id => !Number.isSafeInteger(id) || id < 0 || id === audioToken)) throw new RangeError('LFM3 prompt hint must be text token ids.');
  return [...prefix, ...new Array<number>(audioTokens).fill(audioToken), ...hint, ...suffix];
}

/** The text shown to a decoder that declares `ctcHint`: the CTC text as the adapter was trained to read it. */
export function lfm3CtcHintText(label: string, ctcText: string): string {
  const text = ctcText.normalize('NFKC').split(/\s+/).filter(Boolean).join(' ');
  return text ? label + text : '';
}

/** PyTorch reference cap: int(base + perSecond * seconds). */
export function lfm3MaxNewTokens(assets: Lfm3TextAssets, durationSeconds: number): number {
  if (!Number.isFinite(durationSeconds) || durationSeconds < 0) throw new RangeError('LFM3 duration must be a finite non-negative number of seconds.');
  return Math.trunc(assets.maxNewTokens.base + assets.maxNewTokens.perSecond * durationSeconds);
}

export interface Lfm3PrefillChunk {
  /** Token range [start, end) of the prompt. */
  readonly start: number;
  readonly end: number;
  /** audio_features rows [audioStart, audioEnd) consumed by this chunk's placeholders, in order. */
  readonly audioStart: number;
  readonly audioEnd: number;
}

/** Splits a prompt into prefill runs of at most `maxTokens`, assigning each run exactly the audio rows of its placeholders. */
export function lfm3PrefillChunks(ids: ArrayLike<number>, audioToken: number, maxTokens = LFM3_PREFILL_CHUNK_TOKENS): Lfm3PrefillChunk[] {
  if (!Number.isSafeInteger(maxTokens) || maxTokens < 1) throw new RangeError('Prefill chunk size must be a positive integer.');
  const chunks: Lfm3PrefillChunk[] = [];
  let audio = 0;
  for (let start = 0; start < ids.length; start += maxTokens) {
    const end = Math.min(ids.length, start + maxTokens), audioStart = audio;
    for (let i = start; i < end; i++) if (ids[i] === audioToken) audio++;
    chunks.push({ start, end, audioStart, audioEnd: audio });
  }
  return chunks;
}

/** Suppression mask over the logits width: 1 = never selected. */
export function lfm3SuppressMask(suppressIds: readonly number[], width: number): Uint8Array {
  const mask = new Uint8Array(width);
  for (const id of suppressIds) if (id < width) mask[id] = 1;
  return mask;
}

/** Greedy token: argmax over unsuppressed logits, first maximum on ties; a NaN wins like torch.argmax. */
export function lfm3GreedyToken(logits: ArrayLike<number>, suppress: Uint8Array): number {
  let best = -1, bestValue = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (suppress[i]) continue;
    const value = logits[i];
    if (Number.isNaN(value)) return i;
    if (best < 0 || value > bestValue) { best = i; bestValue = value; }
  }
  if (best < 0) throw new Error('LFM3 logits have no selectable token.');
  return best;
}

/** lfm3-vocab.bin: u32 LE count, u32 LE offsets[count + 1], concatenated token bytes (special tokens empty). */
export class Lfm3Detokenizer {
  readonly count: number;
  readonly #offsets: Uint32Array;
  readonly #bytes: Uint8Array;
  readonly #decoder = new TextDecoder('utf-8');

  constructor(vocab: ArrayBuffer | Uint8Array) {
    const bytes = vocab instanceof Uint8Array ? vocab : new Uint8Array(vocab);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (bytes.byteLength < 8) throw new Error('LFM3 vocab is truncated.');
    const count = view.getUint32(0, true), header = 4 * (count + 2);
    if (count < 1 || header > bytes.byteLength) throw new Error('LFM3 vocab header is malformed.');
    const offsets = new Uint32Array(count + 1);
    for (let i = 0; i <= count; i++) {
      offsets[i] = view.getUint32(4 + 4 * i, true);
      if (i > 0 && offsets[i] < offsets[i - 1]) throw new Error('LFM3 vocab offsets are not monotonic.');
    }
    if (offsets[0] !== 0 || header + offsets[count] !== bytes.byteLength) throw new Error('LFM3 vocab size does not match its offsets.');
    this.count = count;
    this.#offsets = offsets;
    this.#bytes = bytes.subarray(header);
  }

  /** Raw bytes of one token; ids outside the vocabulary (logits padding) and special tokens are empty. */
  tokenBytes(id: number): Uint8Array {
    if (!Number.isSafeInteger(id) || id < 0 || id >= this.count) return this.#bytes.subarray(0, 0);
    return this.#bytes.subarray(this.#offsets[id], this.#offsets[id + 1]);
  }

  /** Concatenated token bytes decoded as UTF-8 (malformed sequences become U+FFFD, like errors="replace"). */
  decode(ids: ArrayLike<number>): string {
    let length = 0;
    for (let i = 0; i < ids.length; i++) length += this.tokenBytes(ids[i]).length;
    const joined = new Uint8Array(length);
    for (let i = 0, at = 0; i < ids.length; i++) { const piece = this.tokenBytes(ids[i]); joined.set(piece, at); at += piece.length; }
    return this.#decoder.decode(joined);
  }
}

export interface Lfm3DecoderSource {
  /** Bytes of lfm3-text.json. */
  readonly textAssets: ArrayBuffer;
  /** Bytes of lfm3-vocab.bin; checked against the asset's SHA-256. */
  readonly vocab: ArrayBuffer;
  /** Decoder graph (.onnx) and its external initializer files (fp16 exports split into several), each registered
   * under the location the graph records. */
  readonly graph: ArrayBuffer;
  readonly externalData: readonly { readonly path: string; readonly data: ArrayBuffer }[];
  /** Static KV geometry the graph was built for (text-decoder.json llm.staticKv). */
  readonly staticKv: Lfm3StaticKv;
}

export interface Lfm3DecoderOptions {
  /** URL prefix of the ORT 1.30 loader/WASM pair (extension: runtime.getURL('dist/vendor/ort-lfm3/')). */
  readonly wasmPaths: string;
  readonly numThreads?: number;
}

export interface Lfm3Token {
  readonly id: number;
  /** 0-based position among generated tokens. */
  readonly index: number;
  /** Untrimmed decode of every generated token so far. */
  readonly text: string;
}

/** Lossless speculative decoding: draft tokens are verified in one run and only the tokens greedy decoding would
 * select are kept, so the generation is greedy decoding's (up to kernel rounding: ORT WebGPU reduces norms in a
 * different order for multi-token runs); drafts change the number of decoder runs only. */
export interface Lfm3Speculation {
  /** Draft token ids continuing `text` (the untrimmed decode of the tokens generated so far); at most `maxTokens`. */
  readonly draft: (text: string, maxTokens: number) => readonly number[];
  /** Most draft tokens verified per run. */
  readonly maxDraftTokens: number;
  /** Most tokens fed per run (pending + draft). ORT WebGPU 1.30 runs q8 MatMulNBits with a 32-row tiled kernel from
   * 4 rows on (about 10x the small-M kernel's time), so 3 keeps verification as cheap as one-token decoding. */
  readonly maxRunTokens: number;
}

/** One decoder run of the speculative loop: the greedy token after each of the last `keep` fed positions. The caller
 * adopts the run's cache with `commit` or drops it with `discard` (exactly one of them). */
export interface Lfm3VerifyRun {
  readonly selected: ArrayLike<number>;
  commit(): void;
  discard(): void;
}

/** Speculative greedy decoding after the first token (`ids` = [first], already emitted). `position` tokens (the prompt)
 * are in the committed cache; `pending` were decided but not committed (the newest token is always last). Each run
 * feeds pending + draft (at most `maxRunTokens`) and keeps logits at the last pending and every draft position: row i
 * predicts the token after draft[i - 1], so the matching draft prefix plus the model's own next token are exactly greedy
 * decoding's tokens. Full acceptance commits the run's cache; otherwise the committed cache stays and the accepted tokens
 * are re-fed next run (the conv state cannot be rolled back). A run without room for a draft commits the pending
 * tokens. Pending never exceeds `maxRunTokens`: after a partial acceptance it is at most the run's size.
 * `emit` records a token and returns whether to continue; `text` is the decode of the tokens emitted so far. */
export async function lfm3Speculate(ids: readonly number[], promptTokens: number, maxNewTokens: number, speculation: Lfm3Speculation,
  text: () => string, emit: (token: number) => boolean, run: (tokens: readonly number[], position: number, keep: number) => Promise<Lfm3VerifyRun>,
  signal?: AbortSignal): Promise<{ runs: number; drafted: number; accepted: number }> {
  let position = promptTokens, pending = [ids[ids.length - 1]!], runs = 0, drafted = 0, accepted = 0, going = ids.length < maxNewTokens;
  while (going) {
    if (signal?.aborted) throw signal.reason ?? new DOMException('LFM3 generation aborted.', 'AbortError');
    const limit = Math.min(speculation.maxDraftTokens, speculation.maxRunTokens - pending.length, maxNewTokens - ids.length - 1);
    const draft = limit > 0 ? speculation.draft(text(), limit).slice(0, limit) : [];
    const verified = await run([...pending, ...draft], position, draft.length + 1);
    runs++;
    let matched = 0;
    while (matched < draft.length && verified.selected[matched] === draft[matched]) matched++;
    drafted += draft.length;
    accepted += matched;
    const full = matched === draft.length;
    if (full) {
      verified.commit();
      position += pending.length + draft.length;
      pending = [];
    } else {
      verified.discard();
    }
    // Accepted draft tokens are in the committed cache after full acceptance; otherwise they are re-fed.
    for (let i = 0; i < matched && going; i++) {
      going = emit(draft[i]!);
      if (!full) pending.push(draft[i]!);
    }
    if (going) {
      going = emit(verified.selected[matched]!);
      pending.push(verified.selected[matched]!);
    }
  }
  return { runs, drafted, accepted };
}

export interface Lfm3GenerateOptions {
  readonly signal?: AbortSignal;
  readonly onToken?: (token: Lfm3Token) => void;
  /** Diagnostics (parity harness): the raw last-position logits (before suppression) from which generated position
   * `index` is selected; a fresh array per step that callers may keep but must not modify. Not combined with
   * `speculation`. */
  readonly onLogits?: (logits: Float32Array, index: number) => void;
  readonly speculation?: Lfm3Speculation;
  /** Token ids of the text shown after the audio (declared `ctcHint`). A hint that does not fit the static cache
   * together with the row's token limit is left out (`Lfm3Generation.hintTokens` 0). */
  readonly hint?: readonly number[];
}

export interface Lfm3Generation {
  /** Generated ids, excluding a final stop id. */
  readonly ids: number[];
  /** Skip-special decode of `ids`, stripped like the PyTorch reference. */
  readonly text: string;
  readonly stoppedBy: 'stop' | 'length';
  readonly stopId: number | null;
  readonly promptTokens: number;
  /** Hint tokens in the prompt (0: none given, or left out because the row would not fit the static cache). */
  readonly hintTokens: number;
  readonly audioTokens: number;
  readonly maxNewTokens: number;
  readonly timings: { readonly prefillMs: number; readonly prefillRuns: number; readonly decodeMs: number; readonly decodeRuns: number;
    /** Speculative runs only: draft tokens verified and accepted. */
    readonly draftedTokens: number; readonly acceptedTokens: number };
}

export interface Lfm3Decoder {
  readonly assets: Lfm3TextAssets;
  readonly detokenizer: Lfm3Detokenizer;
  /** Whether decode runs replay ORT graph captures (false: the adapter refused capture; same graph, uncaptured). */
  readonly graphCapture: boolean;
  audioTokenCount(samples: number): number;
  promptIds(audioTokens: number, hint?: readonly number[]): number[];
  maxNewTokens(durationSeconds: number): number;
  /** Greedy transcription of N x 2048 audio embeddings (row-major Float32Array). Calls are serialized. */
  generate(audioFeatures: Float32Array, durationSeconds: number, options?: Lfm3GenerateOptions): Promise<Lfm3Generation>;
  release(): Promise<void>;
}
