// Text -> CTC targets of the shared encoder's CTC head, used to force-align LLM rows. Exact ports of
// babel_experiment/scripts (golden parity: tests/local-e2e-encode.test.ts, data from export_e2e_ctc_targets.py):
// - E2ETokenizer.encode_word / encode_units / checked_encode / decode (e2e_tag_model.py): SentencePiece ids 0..255,
//   special tokens split longest-first (word-initial special preceded by ▁), blank last;
// - SentencePiece 0.2 unigram EncodeOptimized with the model's nmt_nfkc precompiled charsmap normalizer
//   (darts-clone longest-prefix rules, remove_extra_whitespaces, dummy prefix, ▁ escaping), float32 path scores;
// - build_e2e_tag_corpus_v3.glue_lone_quotes and e2e_tag_text.strip_quotes.
// Unrepresentable text raises E2ETargetEncodingError; nothing is silently dropped.
import { pySplit } from './e2e-text';

export const E2E_CTC_TARGETS_SCHEMA = 'babel-e2e-ctc-targets-v1';
/** Bundle path of the encoder data (LLM-text bundles). */
export const E2E_CTC_TARGETS_PATH = 'e2e/ctc-targets.json';
const SPACE_SYMBOL = '▁';
const UNK_STRING = '⁇';
/** SentencePiece normalizer: at most this many trie matches are considered per position (kMaxTrieResultsSize). */
const MAX_TRIE_RESULTS = 32;

export interface E2ECtcTargetsDocument {
  schema: typeof E2E_CTC_TARGETS_SCHEMA;
  source: { spModelSha256: string; vocabularySha256: string };
  pieces: Array<{ piece: string; score: number; type: 'normal' | 'unknown' }>;
  normalizer: { name: 'nmt_nfkc'; addDummyPrefix: true; removeExtraWhitespaces: true; escapeWhitespaces: true; precompiledCharsmap: string };
  unkPenalty: number;
  specialTokens: string[];
  squareTags: string[];
  squareCatchAll: string;
  angleClasses: string[];
  angleRenderAttributes: Record<string, string>;
  spaceId: number;
  unkId: number;
  blankId: number;
  numClasses: number;
}

/** Python TokenizationError messages, plus the literal-chain failures before encoding. */
export type E2ETargetErrorReason = 'empty-unit' | 'outside-alphabet' | 'not-lossless' | 'unit-not-lossless' | 'quote-only-unit';

export class E2ETargetEncodingError extends Error {
  readonly reason: E2ETargetErrorReason;
  /** First offending unit when known (Python reports none for the global checks). */
  readonly unit: number | null;
  constructor(reason: E2ETargetErrorReason, unit: number | null, message: string) {
    super(message);
    this.name = 'E2ETargetEncodingError';
    this.reason = reason;
    this.unit = unit;
  }
}

// ----------------------------------------------------------------------------- SentencePiece normalizer

const utf8 = new TextEncoder(), utf8Decoder = new TextDecoder('utf-8', { fatal: true });

function decodeBase64(text: string): Uint8Array {
  const binary = atob(text), bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

/** utf8 byte length of the character starting with `byte` (SentencePiece OneCharLen). */
function oneCharLength(byte: number): number {
  return byte < 0x80 ? 1 : byte < 0xc0 ? 1 : byte < 0xe0 ? 2 : byte < 0xf0 ? 3 : 4;
}

/** True when bytes[pos..] starts with a valid UTF-8 character of `length` bytes. */
function validUtf8At(bytes: Uint8Array, pos: number, length: number): boolean {
  if (length === 1) return bytes[pos]! < 0x80;
  if (pos + length > bytes.length) return false;
  for (let i = 1; i < length; i++) if ((bytes[pos + i]! & 0xc0) !== 0x80) return false;
  const first = bytes[pos]!, second = bytes[pos + 1]!;
  if (length === 2) return first >= 0xc2;
  if (length === 3) return !(first === 0xe0 && second < 0xa0) && !(first === 0xed && second >= 0xa0);
  return first <= 0xf4 && !(first === 0xf0 && second < 0x90) && !(first === 0xf4 && second >= 0x90);
}

const REPLACEMENT = new Uint8Array([0xef, 0xbf, 0xbd]), SPACE_BYTES = utf8.encode(SPACE_SYMBOL);

/** nmt_nfkc precompiled charsmap: u32 LE trie size, darts-clone double array, NUL-terminated replacement pool. */
class Charsmap {
  private readonly units: Uint32Array;
  private readonly pool: Uint8Array;

  constructor(blob: Uint8Array) {
    const view = new DataView(blob.buffer, blob.byteOffset, blob.byteLength), size = view.getUint32(0, true);
    if (size % 4 || 4 + size > blob.byteLength) throw new Error('Invalid SentencePiece precompiled charsmap.');
    this.units = new Uint32Array(size / 4);
    for (let i = 0; i < this.units.length; i++) this.units[i] = view.getUint32(4 + 4 * i, true);
    this.pool = blob.subarray(4 + size);
  }

  /** Normalizer::NormalizePrefix: the longest rule matching at `pos` -> [replacement bytes, consumed bytes]. */
  prefix(bytes: Uint8Array, pos: number): [Uint8Array, number] {
    const array = this.units;
    let node = array[0]! , position = (node >>> 10) << ((node & 0x200) >>> 6);
    let longest = 0, value = 0, results = 0;
    for (let i = pos; i < bytes.length; i++) {
      const byte = bytes[i]!;
      position ^= byte;
      if (position >= array.length) break;
      node = array[position]!;
      if ((node & 0x800000ff) >>> 0 !== byte) break;
      position ^= (node >>> 10) << ((node & 0x200) >>> 6);
      if ((node >>> 8) & 1) {
        if (results < MAX_TRIE_RESULTS && i + 1 - pos > longest) {
          longest = i + 1 - pos;
          value = array[position]! & 0x7fffffff;
        }
        results++;
      }
    }
    if (longest) {
      let end = value;
      while (this.pool[end] !== 0) end++;
      return [this.pool.subarray(value, end), longest];
    }
    const length = oneCharLength(bytes[pos]!);
    return validUtf8At(bytes, pos, length) ? [bytes.subarray(pos, pos + length), length] : [REPLACEMENT, 1];
  }

  /** Normalizer::Normalize with remove_extra_whitespaces and escape_whitespaces (spaces -> ▁). */
  normalize(text: string, addDummyPrefix: boolean): string {
    const input = utf8.encode(text), out: number[] = [];
    let pos = 0;
    while (pos < input.length) {
      const [replacement, consumed] = this.prefix(input, pos);
      if (replacement.length !== 1 || replacement[0] !== 0x20) break;
      pos += consumed;
    }
    if (pos >= input.length) return '';
    if (addDummyPrefix) out.push(...SPACE_BYTES);
    let previousSpace = true;
    while (pos < input.length) {
      const [replacement, consumed] = this.prefix(input, pos);
      let start = 0;
      while (previousSpace && start < replacement.length && replacement[start] === 0x20) start++;
      if (start < replacement.length) {
        for (let i = start; i < replacement.length; i++) {
          if (replacement[i] === 0x20) out.push(...SPACE_BYTES);
          else out.push(replacement[i]!);
        }
        previousSpace = replacement[replacement.length - 1] === 0x20;
      }
      pos += consumed;
    }
    while (out.length >= 3 && out[out.length - 3] === SPACE_BYTES[0] && out[out.length - 2] === SPACE_BYTES[1] &&
        out[out.length - 1] === SPACE_BYTES[2]) out.length -= 3;
    return utf8Decoder.decode(new Uint8Array(out));
  }
}

/** Unigram model: Viterbi over pieces (Model::EncodeOptimized), unknown characters as unk with min score - penalty. */
class Unigram {
  private readonly pieces = new Map<string, { id: number; score: number }>();
  private readonly maxPieceChars: number;
  private readonly unkScore: number;

  constructor(document: E2ECtcTargetsDocument, private readonly unkId: number) {
    let minScore = Infinity, maxChars = 1;
    document.pieces.forEach(({ piece, score, type }, id) => {
      if (type !== 'normal') return;
      const value = Math.fround(score);
      minScore = Math.min(minScore, value);
      this.pieces.set(piece, { id, score: value });
      maxChars = Math.max(maxChars, [...piece].length);
    });
    this.maxPieceChars = maxChars;
    this.unkScore = Math.fround(minScore - Math.fround(document.unkPenalty));
  }

  encode(normalized: string): number[] {
    const chars = [...normalized], size = chars.length;
    const score = new Float32Array(size + 1), from = new Int32Array(size + 1).fill(-1), ids = new Int32Array(size + 1);
    for (let start = 0; start < size; start++) {
      const base = score[start]!;
      let piece = '', single = false;
      for (let end = start + 1; end <= Math.min(size, start + this.maxPieceChars); end++) {
        piece += chars[end - 1]!;
        const entry = this.pieces.get(piece);
        if (!entry) continue;
        const candidate = Math.fround(entry.score + base);
        if (from[end] === -1 || candidate > score[end]!) { score[end] = candidate; from[end] = start; ids[end] = entry.id; }
        if (end === start + 1) single = true;
      }
      if (!single) {
        const candidate = Math.fround(this.unkScore + base);
        if (from[start + 1] === -1 || candidate > score[start + 1]!) { score[start + 1] = candidate; from[start + 1] = start; ids[start + 1] = this.unkId; }
      }
    }
    const result: number[] = [];
    for (let end = size; end > 0; end = from[end]!) result.push(ids[end]!);
    return result.reverse();
  }
}

// ----------------------------------------------------------------------------- E2E tokenizer encode

export interface E2ETargetEncoder {
  readonly document: E2ECtcTargetsDocument;
  readonly spaceId: number;
  readonly unkId: number;
  readonly blankId: number;
  /** Decode strings of every class id except blank: pieces with ▁ as space (unk = ⁇), then specials. */
  readonly strings: readonly string[];
  /** SentencePieceProcessor.encode: `continuation` = the dummy-prefix-free processor of word-internal segments. */
  sentencePiece(text: string, continuation?: boolean): number[];
  encodeWord(word: string): number[];
}

/** Validates e2e/ctc-targets.json and builds the encoder. */
export function createE2ETargetEncoder(value: unknown): E2ETargetEncoder {
  const document = value as E2ECtcTargetsDocument;
  const strings = (items: unknown) => Array.isArray(items) && items.every(item => typeof item === 'string');
  if (!document || document.schema !== E2E_CTC_TARGETS_SCHEMA || !Array.isArray(document.pieces) ||
      document.pieces.some(item => typeof item?.piece !== 'string' || !item.piece || typeof item.score !== 'number' ||
        !Number.isFinite(item.score) || (item.type !== 'normal' && item.type !== 'unknown')) ||
      document.normalizer?.name !== 'nmt_nfkc' || document.normalizer.addDummyPrefix !== true ||
      document.normalizer.removeExtraWhitespaces !== true || document.normalizer.escapeWhitespaces !== true ||
      typeof document.normalizer.precompiledCharsmap !== 'string' || typeof document.unkPenalty !== 'number' ||
      !strings(document.squareTags) || typeof document.squareCatchAll !== 'string' || !strings(document.angleClasses) ||
      !document.angleRenderAttributes || typeof document.angleRenderAttributes !== 'object' ||
      document.pieces[document.unkId]?.type !== 'unknown' || document.pieces[document.spaceId]?.piece !== SPACE_SYMBOL ||
      document.pieces.filter(item => item.type === 'unknown').length !== 1 ||
      document.blankId !== document.pieces.length + document.specialTokens.length || document.numClasses !== document.blankId + 1) {
    throw new Error('Unsupported e2e CTC-target encoder data.');
  }
  const charsmap = new Charsmap(decodeBase64(document.normalizer.precompiledCharsmap));
  const unigram = new Unigram(document, document.unkId);
  const pieceCount = document.pieces.length, special = new Map(document.specialTokens.map((token, index) => [token, pieceCount + index]));
  const split = new RegExp(`(${[...document.specialTokens].sort((a, b) => b.length - a.length)
    .map(token => token.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})`, 'u');
  const sentencePiece = (text: string, continuation = false) => unigram.encode(charsmap.normalize(text, !continuation));
  const decodeStrings = [...document.pieces.map(({ piece }, id) => id === document.unkId ? UNK_STRING : piece.replaceAll(SPACE_SYMBOL, ' ')),
    ...document.specialTokens];
  return {
    document, spaceId: document.spaceId, unkId: document.unkId, blankId: document.blankId, strings: decodeStrings, sentencePiece,
    encodeWord(word) {
      const ids: number[] = [];
      let first = true;
      for (const segment of word.split(split)) {
        if (!segment) continue;
        const id = special.get(segment);
        if (id !== undefined) {
          if (first) ids.push(document.spaceId);
          ids.push(id);
        } else ids.push(...sentencePiece(segment, !first));
        first = false;
      }
      return ids;
    },
  };
}

/** The CTC-head layout an e2e sidecar declares. */
export interface E2ECtcHeadVocabulary {
  pieces: readonly string[]; specialTokens: readonly string[]; spaceId: number; unkId: number; blankId: number; numClasses: number;
  angleClasses: readonly string[]; spModelSha256?: string; vocabularySha256?: string;
}

/** The encoder must describe exactly the CTC head of the installed e2e sidecar (decode strings and class layout, and the
 * SentencePiece model / vocabulary hashes when the sidecar records them). */
export function assertE2ETargetEncoderMatches(encoder: E2ETargetEncoder, sidecar: E2ECtcHeadVocabulary): void {
  const { document } = encoder, same = (a: readonly string[], b: readonly string[]) => a.length === b.length && a.every((item, i) => item === b[i]);
  if (!same(encoder.strings.slice(0, document.pieces.length), sidecar.pieces) || !same(document.specialTokens, sidecar.specialTokens) ||
      !same(document.angleClasses, sidecar.angleClasses) || document.spaceId !== sidecar.spaceId || document.unkId !== sidecar.unkId ||
      document.blankId !== sidecar.blankId || document.numClasses !== sidecar.numClasses ||
      sidecar.spModelSha256 !== undefined && sidecar.spModelSha256 !== document.source.spModelSha256 ||
      sidecar.vocabularySha256 !== undefined && sidecar.vocabularySha256 !== document.source.vocabularySha256) {
    throw new Error('The CTC-target encoder data does not match the installed e2e CTC head vocabulary.');
  }
}

export interface E2ETargets {
  ids: number[];
  /** Half-open token range of each unit; consecutive and covering all ids. */
  ranges: Array<[number, number]>;
}

/** E2ETokenizer.decode: `" ".join("".join(strings).split())` over ids[start:end]. */
export function e2eTargetDecode(encoder: E2ETargetEncoder, ids: readonly number[], start = 0, end = ids.length): string {
  let text = '';
  for (let i = start; i < end; i++) text += encoder.strings[ids[i]!]!;
  return pySplit(text).join(' ');
}

/** E2ETokenizer.encode_units: each unit's whitespace words; empty units and <unk> pieces are rejected. */
export function e2eEncodeUnits(encoder: E2ETargetEncoder, units: readonly string[]): E2ETargets {
  const ids: number[] = [], ranges: Array<[number, number]> = [];
  units.forEach((unit, index) => {
    const start = ids.length, words = pySplit(unit);
    if (!words.length) throw new E2ETargetEncodingError('empty-unit', index, 'empty unit');
    for (const word of words) ids.push(...encoder.encodeWord(word));
    ranges.push([start, ids.length]);
  });
  const unk = ids.indexOf(encoder.unkId);
  if (unk >= 0) {
    throw new E2ETargetEncodingError('outside-alphabet', ranges.findIndex(([start, end]) => start <= unk && unk < end),
      'text contains characters outside the SentencePiece alphabet');
  }
  return { ids, ranges };
}

/** E2ETokenizer.checked_encode: encode and require lossless decoding against the NFKC text, whole and per unit. */
export function e2eCheckedEncode(encoder: E2ETargetEncoder, units: readonly string[]): E2ETargets {
  const targets = e2eEncodeUnits(encoder, units);
  if (e2eTargetDecode(encoder, targets.ids) !== pySplit(units.join(' ').normalize('NFKC')).join(' ')) {
    throw new E2ETargetEncodingError('not-lossless', null, 'tokenization is not lossless');
  }
  targets.ranges.forEach(([start, end], index) => {
    if (e2eTargetDecode(encoder, targets.ids, start, end) !== pySplit(units[index]!.normalize('NFKC')).join(' ')) {
      throw new E2ETargetEncodingError('unit-not-lossless', index, 'unit token range does not decode to the unit');
    }
  });
  return targets;
}

// ----------------------------------------------------------------------------- quotes (corpus-v3 targets)

/** build_e2e_tag_corpus_v3.glue_lone_quotes: a unit of quotation marks only joins its neighbour (an opening quote the
 * next unit, a closing one the previous). Returns, per kept unit, the half-open range of input units it covers, and
 * the index (at that moment) of every removed unit, by which span edges shift (`edge -= edge > index`). */
export function e2eGlueLoneQuotes(targets: readonly string[]): { targets: string[]; sources: Array<[number, number]>; removed: number[] } {
  const out = [...targets], sources: Array<[number, number]> = targets.map((_, index) => [index, index + 1]), removed: number[] = [];
  let index = 0;
  while (index < out.length) {
    if (out[index]!.replaceAll('"', '') || out.length === 1) { index++; continue; }
    let quotesBefore = 0;
    for (const unit of out.slice(0, index)) for (const char of unit) if (char === '"') quotesBefore++;
    const opening = quotesBefore % 2 === 0 && index + 1 < out.length || index === 0;
    if (opening) {
      out[index + 1] = out[index]! + out[index + 1]!;
      sources[index + 1] = [sources[index]![0], sources[index + 1]![1]];
    } else {
      out[index - 1] = out[index - 1]! + out[index]!;
      sources[index - 1] = [sources[index - 1]![0], sources[index]![1]];
    }
    out.splice(index, 1);
    sources.splice(index, 1);
    removed.push(index);
  }
  return { targets: out, sources, removed };
}

/** e2e_tag_text.strip_quotes (units only): every `"` removed; a unit of quotes only is unrepresentable. */
export function e2eStripQuotes(units: readonly string[]): string[] {
  return units.map((unit, index) => {
    const text = unit.replaceAll('"', '');
    if (!text) throw new E2ETargetEncodingError('quote-only-unit', index, `unit ${index} consists of quotation marks only`);
    return text;
  });
}
