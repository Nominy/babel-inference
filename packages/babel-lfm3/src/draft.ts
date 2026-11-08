// Draft tokens for lossless speculative LFM3 decoding: the row's CTC text continues what the decoder has generated so
// far, tokenized like the decoder's byte-level BPE tokenizer. Drafts only change speed: verification keeps exactly the
// tokens greedy decoding selects. Pure code (no ORT); ported from babel_experiment/scripts/lfm3_spec_draft_sim.py.

/** lfm3-merges.bin: u32 LE count, then `count` x (left, right, merged) u32 LE token ids in merge-rank order (the
 * tokenizer.json merges whose bytes are Cyrillic, ASCII non-letters or common punctuation). */
export const LFM3_MERGES_PATH = 'lfm3/lfm3-merges.bin';

// tokenizer.json pre-tokenizer (the (?i:...) contractions spelled out: JavaScript has no inline flags).
const PRE_TOKENIZER = /'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
const PAIR = 131072; // > every token id: (left, right) keys stay exact integers

const latin1 = (bytes: Uint8Array) => String.fromCharCode(...bytes);

/** Byte-level BPE encoder over lfm3-vocab.bin token bytes and the merge table (ignore_merges: a pre-token that is a
 * whole vocab entry stays one token). */
export class Lfm3BpeEncoder {
  readonly #whole = new Map<string, number>();
  readonly #bytes = new Int32Array(256).fill(-1);
  readonly #merges = new Map<number, { rank: number; merged: number }>();
  readonly #utf8 = new TextEncoder();

  constructor(vocab: ArrayBuffer, merges: ArrayBuffer) {
    const view = new DataView(vocab), count = view.getUint32(0, true);
    const offsets = new Uint32Array(vocab.slice(4, 4 + (count + 1) * 4)), data = new Uint8Array(vocab, 4 + (count + 1) * 4);
    for (let id = 0; id < count; id++) {
      const token = data.subarray(offsets[id]!, offsets[id + 1]!);
      if (!token.length) continue; // special tokens
      const key = latin1(token);
      if (!this.#whole.has(key)) this.#whole.set(key, id);
      if (token.length === 1 && this.#bytes[token[0]!] === -1) this.#bytes[token[0]!] = id;
    }
    const table = new DataView(merges), entries = table.getUint32(0, true);
    if (merges.byteLength !== 4 + entries * 12) throw new Error('LFM3 merge table size does not match its count.');
    for (let rank = 0; rank < entries; rank++) {
      const at = 4 + rank * 12;
      const left = table.getUint32(at, true), right = table.getUint32(at + 4, true), merged = table.getUint32(at + 8, true);
      if (left >= count || right >= count || merged >= count) throw new Error('LFM3 merge table names unknown tokens.');
      const key = left * PAIR + right;
      if (!this.#merges.has(key)) this.#merges.set(key, { rank, merged });
    }
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    for (const match of text.matchAll(PRE_TOKENIZER)) {
      const bytes = this.#utf8.encode(match[0]);
      const whole = this.#whole.get(latin1(bytes));
      if (whole !== undefined) { ids.push(whole); continue; }
      const parts = Array.from(bytes, byte => this.#bytes[byte]!);
      if (parts.includes(-1)) throw new Error('LFM3 vocab lacks a byte token.');
      for (;;) {
        let best = -1, bestRank = Infinity, merged = 0;
        for (let i = 0; i + 1 < parts.length; i++) {
          const merge = this.#merges.get(parts[i]! * PAIR + parts[i + 1]!);
          if (merge && merge.rank < bestRank) { best = i; bestRank = merge.rank; merged = merge.merged; }
        }
        if (best < 0) break;
        parts.splice(best, 2, merged);
      }
      ids.push(...parts);
    }
    return ids;
  }
}

const norm = (word: string) => word.toLowerCase().replaceAll('ё', 'е').replace(/[^\p{L}\p{N}_-]+/gu, '');
const foldE = (text: string) => text.toLowerCase().replaceAll('ё', 'е');

/** CTC words without tags ([...], {СКАЗ:, {ИСКАЖ:, }, *), keeping `--` and `...`. */
function ctcWords(text: string): string[] {
  const cleaned = text.replace(/\[[^\]]*\]/g, ' ').replace(/\{(СКАЗ|ИСКАЖ):/g, ' ').replaceAll('}', ' ').replaceAll('*', ' ');
  return cleaned.split(/\s+/).filter(word => word && (norm(word) || word === '--' || word === '...'));
}

/** Upper-cases the first letter of the text (when `start`) and of every word after . ? ! */
function sentenceCase(text: string, start: boolean): string {
  let capital = start;
  return text.replace(/\S+|\s+/g, token => {
    if (/^\s/.test(token)) return token;
    const out = capital && /^\p{L}/u.test(token) ? token[0]!.toUpperCase() + token.slice(1) : token;
    capital = /[.?!]$/.test(token);
    return out;
  });
}

/** Continues the generated text with the row's CTC words (alignment on case- and punctuation-free words near the
 * expected position; completes a partially generated word). */
export class Lfm3CtcDrafter {
  readonly #words: string[];
  readonly #normed: string[];
  /** CTC index of the last exactly matched generated word and the generated word count then: words the CTC lacks (or
   * adds) shift the expected position only until the next exact match. One drafter per decoding (text only grows). */
  #anchor = -1;
  #anchorCount = 0;

  constructor(ctcText: string, private readonly encoder: Lfm3BpeEncoder) {
    this.#words = ctcWords(ctcText);
    this.#normed = this.#words.map(norm);
  }

  /** Draft text after `generated` (the decoded generation so far), using at most `maxWords` further CTC words. */
  draftText(generated: string, maxWords: number): string {
    const gen = generated.split(/\s+/).filter(Boolean), words = this.#words;
    if (!gen.length) return sentenceCase(words.slice(0, maxWords).join(' '), true);
    const last = norm(gen[gen.length - 1]!);
    const count = gen.filter(word => norm(word)).length;
    const expected = this.#anchor + (count - this.#anchorCount); // CTC index of the last generated word
    let best: { score: number; index: number; exact: boolean } | null = null;
    for (let index = Math.max(0, expected - 3); index < Math.min(words.length, expected + 5); index++) {
      const word = this.#normed[index]!;
      if (!last || !word) continue;
      const exact = word === last;
      if (!exact && !word.startsWith(last)) continue;
      let score = Math.abs(index - expected) + (exact ? 0 : 1.5);
      if (gen.length > 1 && index > 0 && this.#normed[index - 1] === norm(gen[gen.length - 2]!)) score -= 2;
      if (!best || score < best.score) best = { score, index, exact };
    }
    if (!best) {
      const start = Math.min(Math.max(expected + 1, 0), words.length), rest = words.slice(start, start + maxWords);
      return rest.length ? ' ' + rest.join(' ') : '';
    }
    if (best.exact) { this.#anchor = best.index; this.#anchorCount = count; }
    const surface = words[best.index]!, generatedLast = gen[gen.length - 1]!;
    const remainder = foldE(surface).startsWith(foldE(generatedLast)) ? surface.slice(generatedLast.length) : '';
    const rest = words.slice(best.index + 1, best.index + 1 + maxWords).join(' ');
    return sentenceCase(remainder + (rest ? ' ' + rest : ''), /[.?!]$/.test(generated.trimEnd()));
  }

  /** Up to `maxTokens` draft token ids after `generated`. */
  draft(generated: string, maxTokens: number): number[] {
    if (maxTokens <= 0) return [];
    const text = this.draftText(generated, maxTokens);
    return text ? this.encoder.encode(text).slice(0, maxTokens) : [];
  }
}
