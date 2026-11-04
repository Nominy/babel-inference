// Selected decoder contract: babel_experiment/scripts/e2e_lm_decode.py, max semiring.
// Counts are immutable and shared across chunks. Search state/cache is per chunk; nothing grows with lane duration.
import { biasedScores, constrainedLabels, e2eFinal, type E2EGrammar, type E2EScores } from './e2e-decoder';
import type { E2ETokenizer } from './e2e-text';

export interface E2ELmSearchParams {
  semiring: 'max'; beam: number; topk: number; prune: number; alpha: number; beta: number;
}

interface LmDocument {
  schema: 'babel-e2e-trigram-kn-v1'; discount: number; words: string[];
  unigram: { word: number[]; count: number[]; total: number; types: number };
  bigramContext: number[]; bigram: number[]; trigramContext: number[]; trigram: number[];
}

export interface E2ELanguageModel {
  wordId(word: string): number;
  readonly start: number;
  readonly end: number;
  /** Unknown words/history ids are -1. Never combine a negative id into a packed numeric key. */
  logp(u: number, v: number, w: number): number;
  /** TrigramKN.vocab: the word has a unigram (continuation) count. */
  inVocabulary(word: string): boolean;
}

export function parseE2ELanguageModel(value: unknown): E2ELanguageModel {
  const doc = value as LmDocument;
  if (doc?.schema !== 'babel-e2e-trigram-kn-v1' || !Array.isArray(doc.words) || !doc.words.length ||
      !Number.isFinite(doc.discount) || doc.discount <= 0 || doc.discount >= 1) throw new Error('Invalid e2e word LM');
  const size = doc.words.length;
  if (!Number.isSafeInteger(size ** 3)) throw new Error('Word LM exceeds exact numeric-key capacity');
  const ids = new Map<string, number>();
  for (let i = 0; i < size; i++) {
    const word = doc.words[i]!;
    if (typeof word !== 'string' || ids.has(word)) throw new Error('Word LM has invalid or duplicate words');
    ids.set(word, i);
  }
  const wordId = (word: string) => ids.get(word) ?? -1;
  const start = wordId('<s>'), end = wordId('</s>');
  if (start < 0 || end < 0) throw new Error('Word LM lacks sentence boundaries');
  const validId = (n: number) => Number.isSafeInteger(n) && n >= 0 && n < size;
  const count = (n: number) => Number.isSafeInteger(n) && n > 0;
  const u = doc.unigram;
  if (!u || !Array.isArray(u.word) || !Array.isArray(u.count) || u.word.length !== u.count.length ||
      u.types !== u.word.length || !count(u.total)) throw new Error('Invalid word LM unigrams');
  const denominator = u.total + 0.5 * (u.types + 1), oov = 0.5 / denominator;
  const unigram = new Float64Array(size).fill(oov), vocabulary = new Set<string>();
  for (let i = 0; i < u.word.length; i++) {
    if (!validId(u.word[i]!) || !count(u.count[i]!)) throw new Error('Invalid word LM unigram entry');
    unigram[u.word[i]!] = (u.count[i]! + 0.5) / denominator;
    vocabulary.add(doc.words[u.word[i]!]!);
  }
  const context1Count = new Float64Array(size), context1Types = new Float64Array(size);
  const context2 = new Map<number, number>();
  const b = doc.bigramContext, t = doc.trigramContext;
  if (!Array.isArray(b) || b.length % 3 || !Array.isArray(t) || t.length % 4) throw new Error('Invalid word LM context layout');
  const context2Count = new Float64Array(t.length / 4), context2Types = new Float64Array(t.length / 4);
  for (let i = 0; i < b.length; i += 3) {
    if (!validId(b[i]!) || !count(b[i + 1]!) || !count(b[i + 2]!)) throw new Error('Invalid word LM bigram context');
    context1Count[b[i]!] = b[i + 1]!; context1Types[b[i]!] = b[i + 2]!;
  }
  for (let i = 0; i < t.length; i += 4) {
    if (!validId(t[i]!) || !validId(t[i + 1]!) || !count(t[i + 2]!) || !count(t[i + 3]!)) throw new Error('Invalid word LM trigram context');
    context2.set(t[i]! * size + t[i + 1]!, i / 4);
    context2Count[i / 4] = t[i + 2]!; context2Types[i / 4] = t[i + 3]!;
  }
  const bigram = new Map<number, number>(), trigram = new Map<number, number>();
  for (const [flat, width, table] of [[doc.bigram, 3, bigram], [doc.trigram, 4, trigram]] as const) {
    if (!Array.isArray(flat) || flat.length % width) throw new Error('Invalid word LM count layout');
    for (let i = 0; i < flat.length; i += width) {
      let key = 0;
      for (let j = 0; j < width - 1; j++) {
        if (!validId(flat[i + j]!)) throw new Error('Invalid word LM word index');
        key = key * size + flat[i + j]!;
      }
      if (!count(flat[i + width - 1]!)) throw new Error('Invalid word LM count');
      table.set(key, flat[i + width - 1]!);
    }
  }
  const discount = doc.discount;
  return {
    wordId, start, end,
    inVocabulary: word => vocabulary.has(word),
    logp(a: number, b: number, c: number): number {
      let p = c < 0 ? oov : unigram[c]!;
      const n1 = b < 0 ? 0 : context1Count[b]!;
      if (n1) p = Math.max((c < 0 ? 0 : bigram.get(b * size + c) ?? 0) - discount, 0) / n1 + discount * context1Types[b]! / n1 * p;
      const row = a < 0 || b < 0 ? undefined : context2.get(a * size + b);
      if (row !== undefined) {
        const n2 = context2Count[row]!;
        p = Math.max((c < 0 ? 0 : trigram.get((a * size + b) * size + c) ?? 0) - discount, 0) / n2 + discount * context2Types[row]! / n2 * p;
      }
      return Math.log(p);
    },
  };
}

// Python casefold differs from lower() on these characters after projection onto [a-zа-я0-9-].
const FOLD: Readonly<Record<string, string>> = {
  'ß': 'ss', 'ŉ': 'n', 'ſ': 's', 'ǰ': 'j', 'ᲀ': 'в', 'ᲁ': 'д', 'ᲂ': 'о', 'ᲃ': 'с', 'ᲄ': 'т', 'ᲅ': 'т', 'ᲆ': 'ъ',
  'ẖ': 'h', 'ẗ': 't', 'ẘ': 'w', 'ẙ': 'y', 'ẚ': 'a', 'ẞ': 'ss', 'ﬀ': 'ff', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬃ': 'ffi', 'ﬄ': 'ffl', 'ﬅ': 'st', 'ﬆ': 'st',
};
export function normalizeE2ELmWord(word: string): string {
  return word.replace(/[ßŉſǰᲀ-ᲆẖ-ẚẞﬀ-ﬆ]/gu, c => FOLD[c]!).toLowerCase().replace(/ё/g, 'е')
    .replace(/[^a-zа-я0-9-]+/g, '').replace(/^-+|-+$/g, '');
}

interface Prefix {
  id: number; parent: Prefix | null; token: number; state: number;
  u: number; v: number; pending: string; lmScore: number;
  /** Open stutter fragment (normalized `X` of a word `X-`) the next word must begin with; '' for none. */
  stutter: string;
}
interface Beam { prefix: Prefix; pb: number; pnb: number }
const NEG = -1e30;

/** e2e_lm_decode.Searcher._closes: word-closing checks on `pending`. Returns the new open stutter fragment ('' for
 * none), or null when the closed word is rejected:
 * - _doubled: a CTC piece-boundary duplicate (`ттам`), i.e. an out-of-LM word that becomes an LM word when one letter
 *   of a doubled pair is removed;
 * - _stutter (Babel `normalized-stutters`): the word does not begin with the open fragment of a preceding `X-`. */
function closeCheck(lm: E2ELanguageModel, stutter: string, pending: string): string | null {
  const word = normalizeE2ELmWord(pending);
  if (!word) return stutter;
  if (!lm.inVocabulary(word)) {
    for (let i = 0; i < word.length - 1; i++) {
      if (word[i] === word[i + 1] && lm.inVocabulary(word.slice(0, i) + word.slice(i + 1))) return null;
    }
  }
  if (stutter && !word.startsWith(stutter)) return null;
  return pending.endsWith('-') ? word : '';
}

/** Best retained max-path prefix. Candidate ties and beam ties preserve the Python reference's insertion order.
 * `terminal`: the frames are a whole row (the grammar's row-end accept set). */
export function searchE2ELm(scores: Float32Array, frames: number, tokenizer: E2ETokenizer, grammar: E2EGrammar,
  lm: E2ELanguageModel, params: E2ELmSearchParams, terminal = false): number[] | null {
  const { vocabularySize: size, blank, next } = grammar;
  if (params.semiring !== 'max' || !Number.isSafeInteger(params.beam) || params.beam < 1 ||
      !Number.isSafeInteger(params.topk) || params.topk < 1 || ![params.prune, params.alpha, params.beta].every(Number.isFinite) ||
      params.prune < 0 || scores.length < frames * size) throw new Error('Invalid e2e LM search parameters');
  const root: Prefix = { id: 0, parent: null, token: -1, state: 0, u: lm.start, v: lm.start, pending: '', lmScore: 0, stutter: '' };
  let beams: Beam[] = [{ prefix: root, pb: 0, pnb: NEG }], serial = 1;
  // Child prefix per (parent, token); null when the word it closes is rejected (closeCheck).
  const children = new Map<number, Prefix | null>();
  const boundary = new Set<number>();
  for (const [token, id] of tokenizer.specialIds) if (token !== '}') boundary.add(id);
  const topk = Math.min(params.topk, size), candidates = new Int32Array(topk);
  const close = (prefix: Prefix): { u: number; v: number; gain: number } => {
    const word = normalizeE2ELmWord(prefix.pending);
    if (!word) return { u: prefix.u, v: prefix.v, gain: 0 };
    const id = lm.wordId(word);
    return { u: prefix.v, v: id, gain: params.alpha * lm.logp(prefix.u, prefix.v, id) + params.beta };
  };
  for (let t = 0; t < frames; t++) {
    const offset = t * size;
    let candidateCount = 0;
    // Stable descending top-k without sorting/copying the complete vocabulary at every frame.
    for (let token = 0; token < size; token++) {
      let position = Math.min(candidateCount, topk);
      while (position > 0 && scores[offset + token]! > scores[offset + candidates[position - 1]!]!) position--;
      if (position < topk) {
        for (let j = Math.min(candidateCount, topk - 1); j > position; j--) candidates[j] = candidates[j - 1]!;
        candidates[position] = token;
        candidateCount = Math.min(candidateCount + 1, topk);
      }
    }
    const cutoff = Math.fround(scores[offset + candidates[0]!]! - params.prune);
    const fresh = new Map<number, Beam>();
    const add = (prefix: Prefix, pb: number, pnb: number) => {
      const existing = fresh.get(prefix.id);
      if (existing) { existing.pb = Math.max(existing.pb, pb); existing.pnb = Math.max(existing.pnb, pnb); }
      else fresh.set(prefix.id, { prefix, pb, pnb });
    };
    for (const entry of beams) {
      const prefix = entry.prefix, total = Math.max(entry.pb, entry.pnb), last = prefix.token;
      add(prefix, total + scores[offset + blank]!, NEG);
      if (last >= 0) add(prefix, NEG, entry.pnb + scores[offset + last]!);
      for (let k = 0; k < candidateCount; k++) {
        const token = candidates[k]!;
        if (token === blank || scores[offset + token]! < cutoff) continue;
        const state = next[prefix.state * size + token]!;
        if (state < 0) continue;
        const base = token === last ? entry.pb : total;
        if (base <= NEG) continue;
        const key = prefix.id * size + token;
        let child = children.get(key);
        if (child === undefined) {
          const isBoundary = boundary.has(token), wordStart = tokenizer.wordStart[token]!;
          let u = prefix.u, v = prefix.v, lmScore = prefix.lmScore, pending = prefix.pending;
          let stutter: string | null = prefix.stutter;
          if (isBoundary || wordStart) {
            stutter = closeCheck(lm, prefix.stutter, prefix.pending);
            const closed = close(prefix);
            u = closed.u; v = closed.v; lmScore += closed.gain;
            pending = isBoundary ? '' : tokenizer.strings[token]!;
          } else pending += tokenizer.strings[token]!;
          child = stutter === null ? null : { id: serial++, parent: prefix, token, state, u, v, lmScore, pending, stutter };
          children.set(key, child);
        }
        if (child) add(child, NEG, base + scores[offset + token]!);
      }
    }
    beams = Array.from(fresh.values()).sort((a, b) =>
      (Math.max(b.pb, b.pnb) + b.prefix.lmScore) - (Math.max(a.pb, a.pnb) + a.prefix.lmScore)).slice(0, params.beam);
  }
  const final = e2eFinal(grammar, terminal);
  let best: Prefix | null = null, bestScore = NEG;
  for (const entry of beams) {
    const prefix = entry.prefix;
    if (!final[prefix.state] || closeCheck(lm, prefix.stutter, prefix.pending) === null) continue;
    const closed = close(prefix);
    const score = Math.max(entry.pb, entry.pnb) + prefix.lmScore + closed.gain + params.alpha * lm.logp(closed.u, closed.v, lm.end);
    if (score > bestScore) { best = prefix; bestScore = score; }
  }
  if (!best) return null;
  const result: number[] = [];
  for (let prefix = best; prefix.parent; prefix = prefix.parent) result.push(prefix.token);
  result.reverse();
  return result;
}

/** Float32 CTC Viterbi alignment, matching batched_viterbi: stay > advance one > advance two on ties;
 * terminal ties choose the final token rather than blank. No word timestamps are fabricated. */
export function alignE2EIds(scores: Float32Array, frames: number, size: number, blank: number, ids: readonly number[]): Int32Array {
  const positions = alignE2EPositions(scores, frames, size, blank, ids), labels = new Int32Array(frames).fill(blank);
  positions.forEach((position, t) => { if (position >= 0) labels[t] = ids[position]!; });
  return labels;
}

/** alignE2EIds as the target position emitted at each frame (-1 = blank): repeated ids stay distinguishable. */
export function alignE2EPositions(scores: Float32Array, frames: number, size: number, blank: number, ids: readonly number[]): Int32Array {
  const labels = new Int32Array(frames).fill(-1);
  if (!ids.length) return labels;
  if (!frames) throw new Error('Nonempty beam hypothesis has no CTC frames');
  if (ids.length > frames) throw new Error('Beam hypothesis has no finite CTC alignment');
  const width = 2 * ids.length + 1, symbols = new Int32Array(width).fill(blank);
  for (let i = 0; i < ids.length; i++) symbols[2 * i + 1] = ids[i]!;
  // Keep ordinary rows on the original single-pass lattice. Large rows retain
  // exact FP32 score checkpoints and replay one trace block at a time, never
  // split the LM/CTC hypothesis or change Viterbi's comparison/rounding order.
  const dense = frames * width <= 1024 * 1024;
  const blockFrames = dense ? frames : Math.min(frames - 1, Math.ceil(2 * Math.sqrt(frames - 1)));
  const blocks = dense ? 0 : Math.ceil((frames - 1) / blockFrames);
  const back = new Uint8Array(blockFrames * width);
  const checkpoints = dense ? null : new Float32Array(blocks * width);
  let previous = new Float32Array(width).fill(-Infinity), current = new Float32Array(width);
  previous[0] = scores[blank]!; previous[1] = scores[ids[0]!]!;
  if (checkpoints) checkpoints.set(previous);
  for (let t = 1; t < frames; t++) {
    const row = t * size, trace = (dense ? t : (t - 1) % blockFrames) * width;
    for (let s = 0; s < width; s++) {
      let value = previous[s]!, advance = 0;
      if (s > 0 && previous[s - 1]! > value) { value = previous[s - 1]!; advance = 1; }
      if (s >= 3 && (s & 1) && symbols[s] !== symbols[s - 2] && previous[s - 2]! > value) {
        value = previous[s - 2]!; advance = 2;
      }
      current[s] = Math.fround(value + scores[row + symbols[s]!]!);
      back[trace + s] = advance;
    }
    const swap = previous; previous = current; current = swap;
    if (checkpoints && t % blockFrames === 0 && t < frames - 1) checkpoints.set(previous, t / blockFrames * width);
  }
  let s = previous[width - 1]! > previous[width - 2]! ? width - 1 : width - 2;
  if (!Number.isFinite(previous[s]!)) throw new Error('Beam hypothesis has no finite CTC alignment');
  if (dense) {
    for (let t = frames - 1; t >= 0; t--) {
      if (s & 1) labels[t] = (s - 1) / 2;
      s -= back[t * width + s]!;
    }
    return labels;
  }
  // B ~= 2*sqrt(T) minimizes W*(B + 4*ceil((T-1)/B)) trace/checkpoint
  // bytes. With two score rows and symbols, workspace is that + 12*W bytes.
  // The final block's trace is still present from the forward pass.
  for (let block = blocks - 1; block >= 0; block--) {
    const start = block * blockFrames, end = Math.min(frames - 1, start + blockFrames);
    if (block !== blocks - 1) {
      previous.set(checkpoints!.subarray(block * width, (block + 1) * width));
      for (let t = start + 1; t <= end; t++) {
        const row = t * size, trace = (t - start - 1) * width;
        for (let state = 0; state < width; state++) {
          let value = previous[state]!, advance = 0;
          if (state > 0 && previous[state - 1]! > value) { value = previous[state - 1]!; advance = 1; }
          if (state >= 3 && (state & 1) && symbols[state] !== symbols[state - 2] && previous[state - 2]! > value) {
            value = previous[state - 2]!; advance = 2;
          }
          current[state] = Math.fround(value + scores[row + symbols[state]!]!);
          back[trace + state] = advance;
        }
        const swap = previous; previous = current; current = swap;
      }
    }
    for (let t = end; t > start; t--) {
      if (s & 1) labels[t] = (s - 1) / 2;
      s -= back[(t - start - 1) * width + s]!;
    }
  }
  if (s & 1) labels[0] = (s - 1) / 2;
  return labels;
}

/** e2e_lm_decode._decode: LM search; for a whole row (`terminal`) whose beam keeps no prefix that can end the row, the
 * LM search again without the row-end rule (keep the LM text, give up row-end punctuation); only then the canonical
 * grammatical path (chunk accept set). `fallback` reports that last, LM-free case. */
export function decodeE2ELm(logProbs: E2EScores, frames: number, tokenizer: E2ETokenizer, grammar: E2EGrammar,
  bias: Float32Array, lm: E2ELanguageModel, params: E2ELmSearchParams, terminal = false): { labels: Int32Array; fallback: boolean } {
  const scores = biasedScores(logProbs, frames, grammar.vocabularySize, bias);
  let ids = searchE2ELm(scores, frames, tokenizer, grammar, lm, params, terminal);
  if (ids === null && terminal) ids = searchE2ELm(scores, frames, tokenizer, grammar, lm, params, false);
  const fallback = ids === null;
  if (ids === null) {
    const canonical = constrainedLabels(scores, frames, grammar);
    ids = [];
    let previous = grammar.blank;
    for (const token of canonical) {
      if (token !== grammar.blank && token !== previous) ids.push(token);
      previous = token;
    }
  }
  return { labels: alignE2EIds(scores, frames, grammar.vocabularySize, grammar.blank, ids), fallback };
}
