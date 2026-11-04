// Exact port of babel_experiment/scripts/e2e_constrained.py (best grammatical CTC path under the annotation grammar
// and the Babel lint automaton) and the greedy path collapse of e2e_tag_model.greedy_paths. Every score is float32
// like the numpy reference: values are stored in Float32Array and each addition is rounded with Math.fround, ties
// resolve exactly as numpy (argmax = first index, stable argsort, strict improvements in the source order of the
// vectorized updates).
import type { E2ETokenizer } from './e2e-text';

/** Annotation states: OUT --{СКАЗ:--> OPEN --piece--> IN --piece--> IN --}--> OUT. */
const OUT = 0, OPEN = 1, IN = 2;
const NEG = Math.fround(-1e30);
/** Flattened start state: annotation OUT x lint START. */
const START = 0;

// Lint element kinds (e2e_constrained.K_*): K_WORDV ends in a vowel or ь/ъ; K_ELL_LEAD is a row/word-opening `...`;
// K_NUM ends in a digit; K_NUMP is punctuation after a digit.
const K_START = 0, K_WORD = 1, K_SPACE = 2, K_TERM = 3, K_SOFT = 4, K_D1 = 5, K_D1F = 6, K_DD = 7, K_ELL = 8, K_TAG = 9,
  K_WORDV = 10, K_ELL_LEAD = 11, K_NUM = 12, K_NUMP = 13;
// Lint token classes (low 4 bits) and flag bits (e2e_constrained.C_*).
const C_WS_UPPER = 0, C_WS_LOWER = 1, C_WS_OTHER = 2, C_CONT_UPPER = 3, C_CONT_LOWER = 4, C_CONT_OTHER = 5, C_SPACE = 6,
  C_TERM = 7, C_SOFT = 8, C_D1 = 9, C_DD = 10, C_ELL = 11, C_TAG = 12, C_CURLY = 13, C_FORBID = 14, C_CONT_SIGN = 15;
const ENDS_SIGN_BLOCK = 16, ENDS_DIGIT = 32, TERMINAL_TAG = 64;
const GLUE_BLOCKED = new Set([K_TERM, K_SOFT, K_DD, K_ELL, K_D1F, K_TAG, K_NUMP]);
const isWord = (kind: number): boolean => kind === K_WORD || kind === K_WORDV || kind === K_NUM;

/** Lint state (kind, term, cap) packed as kind << 2 | term << 1 | cap. */
const lintState = (kind: number, term: boolean, cap: boolean): number => kind << 2 | (term ? 2 : 0) | (cap ? 1 : 0);

/** e2e_constrained.lint_step: successor lint state, or -1 when the token is rejected. */
function lintStep(state: number, code: number): number {
  const kind = state >> 2, term = (state & 2) !== 0, cap = (state & 1) !== 0, cls = code & 15;
  const word = code & ENDS_DIGIT ? K_NUM : code & ENDS_SIGN_BLOCK ? K_WORDV : K_WORD;
  if (cls === C_WS_UPPER || cls === C_WS_LOWER || cls === C_WS_OTHER) {
    return cap && cls === C_WS_LOWER ? -1 : lintState(word, false, false);
  }
  if (cls === C_CONT_UPPER || cls === C_CONT_LOWER || cls === C_CONT_OTHER || cls === C_CONT_SIGN) {
    // minus sign `-2`; numbers `2,5`
    if ((kind === K_D1F || kind === K_NUMP) && cls === C_CONT_OTHER) return lintState(word, false, false);
    if (GLUE_BLOCKED.has(kind) || cap && (cls === C_CONT_LOWER || cls === C_CONT_SIGN)) return -1;
    if (cls === C_CONT_SIGN && kind !== K_WORD) return -1; // ь/ъ only after a consonant inside a word (no `ьь`)
    return lintState(word, false, false);
  }
  if (cls === C_SPACE) {
    if (kind === K_START) return state; // a leading space (encoded before a row-initial tag) keeps the row empty
    return kind === K_D1F ? lintState(K_SPACE, false, false) : lintState(K_SPACE, term, cap);
  }
  if (cls === C_TERM) {
    if (kind === K_NUM) return lintState(K_NUMP, true, true);
    return isWord(kind) ? lintState(K_TERM, true, true) : -1;
  }
  if (cls === C_SOFT) {
    if (kind === K_NUM) return lintState(K_NUMP, true, false);
    return isWord(kind) ? lintState(K_SOFT, true, false) : -1;
  }
  if (cls === C_D1) {
    if (isWord(kind)) return lintState(K_D1, true, false);
    return kind === K_SPACE || kind === K_START ? lintState(K_D1F, false, false) : -1;
  }
  if (cls === C_DD) return isWord(kind) ? lintState(K_DD, true, false) : -1;
  if (cls === C_ELL) {
    if (kind === K_SPACE || kind === K_START) return lintState(K_ELL_LEAD, true, cap);
    return isWord(kind) || kind === K_DD ? lintState(K_ELL, true, false) : -1;
  }
  if (cls === C_TAG) return lintState(K_TAG, kind === K_START || (code & TERMINAL_TAG) !== 0 || term, cap);
  if (cls === C_CURLY) return lintState(K_WORD, false, false);
  return -1;
}

const ALPHA = /\p{L}/u, UPPER = /\p{Lu}/u;
/** Python str.isdigit(): decimal digits plus the Numeric_Type=Digit characters (superscripts, circled digits, ...). */
const DIGIT = /[\p{Nd}\u{b2}-\u{b3}\u{b9}\u{1369}-\u{1371}\u{19da}\u{2070}\u{2074}-\u{2079}\u{2080}-\u{2089}\u{2460}-\u{2468}\u{2474}-\u{247c}\u{2488}-\u{2490}\u{24ea}\u{24f5}-\u{24fd}\u{24ff}\u{2776}-\u{277e}\u{2780}-\u{2788}\u{278a}-\u{2792}\u{10a40}-\u{10a43}\u{10e60}-\u{10e68}\u{11052}-\u{1105a}\u{1f100}-\u{1f10a}]/u;
const SIGN_BLOCK_LETTERS = new Set('аеёиоуыэюяьъ');

/** e2e_constrained._word_class over the code points of a piece text. */
function wordClass(text: string, upper: number, lower: number, other: number): number {
  const chars = Array.from(text);
  const first = chars[0];
  let cls = first !== undefined && ALPHA.test(first) ? UPPER.test(first) ? upper : lower : other;
  if (cls === C_CONT_LOWER && (first === 'ь' || first === 'ъ')) cls = C_CONT_SIGN;
  const last = chars[chars.length - 1];
  if (last === undefined) return cls;
  if (DIGIT.test(last)) return cls | ENDS_DIGIT;
  return cls | (SIGN_BLOCK_LETTERS.has(last.toLowerCase()) ? ENDS_SIGN_BLOCK : 0);
}

/** e2e_constrained.lint_classes: per vocabulary id (blank last) its lint token class. */
export function e2eLintClasses(tokenizer: E2ETokenizer): Int32Array {
  const strings = tokenizer.strings, classes = new Int32Array(strings.length + 1).fill(C_FORBID);
  const special = new Set(tokenizer.specialIds.values());
  strings.forEach((string, index) => {
    if (tokenizer.squareIds.has(index)) classes[index] = C_TAG | (string === '[неразборчиво]' ? TERMINAL_TAG : 0);
    else if (special.has(index)) classes[index] = string === '--' ? C_DD : string === '...' ? C_ELL : C_CURLY;
    else if (index === tokenizer.spaceId) classes[index] = C_SPACE;
    else if (string === '.' || string === '?' || string === '!') classes[index] = C_TERM;
    else if (string === ',' || string === ':' || string === ';') classes[index] = C_SOFT;
    else if (string === '-') classes[index] = C_D1;
    else if (/["«»—⁇]/u.test(string)) classes[index] = C_FORBID;
    else if (string.startsWith(' ')) classes[index] = wordClass(string.slice(1), C_WS_UPPER, C_WS_LOWER, C_WS_OTHER);
    else classes[index] = wordClass(string, C_CONT_UPPER, C_CONT_LOWER, C_CONT_OTHER);
  });
  return classes;
}

export interface E2EGrammar {
  vocabularySize: number;
  blank: number;
  /** Flattened product states (annotation x lint); state 0 is the start. */
  states: number;
  /** next[state * V + token]: successor state, -1 when the token is illegal there. */
  next: Int16Array;
  /** Accepting states of a chunk (annotation OUT). */
  accept: Uint8Array;
  /** Accepting states of a whole row: annotation OUT and the terminal-punctuation rule holds. */
  acceptTerminal: Uint8Array;
}

/** e2e_constrained.Grammar.final. */
export function e2eFinal(grammar: E2EGrammar, terminal: boolean): Uint8Array {
  return terminal ? grammar.acceptTerminal : grammar.accept;
}

/** e2e_constrained.Grammar: the annotation grammar, times the lint automaton when `lint` classes are given. Lint
 * states are numbered in the reference's BFS order over token ids, so every table equals the Python one. */
export function e2eGrammar(options: {
  vocabularySize: number; blank: number; openId: number; closeId: number;
  specialIds: Iterable<number>; forbiddenIds: Iterable<number>; lint?: ArrayLike<number>;
}): E2EGrammar {
  const { vocabularySize: size, blank, openId, closeId, lint } = options;
  const special = new Set(options.specialIds), forbidden = new Set(options.forbiddenIds);
  if (lint && lint.length !== size) throw new Error('Lint classes differ from the vocabulary');
  const annotation = new Int8Array(3 * size).fill(-1);
  for (let token = 0; token < size; token++) {
    if (token === blank || forbidden.has(token)) continue;
    const cls = lint ? lint[token]! & 15 : -1;
    if (token === openId) annotation[OUT * size + token] = OPEN;
    else if (token === closeId) annotation[IN * size + token] = OUT;
    else if (special.has(token) && (!lint || cls === C_TAG || cls === C_CURLY)) annotation[OUT * size + token] = OUT;
    else {
      annotation[OUT * size + token] = OUT;
      annotation[OPEN * size + token] = IN;
      annotation[IN * size + token] = IN;
    }
  }
  const lintStates = [lintState(K_START, false, false)];
  let lintNext = new Int32Array(size);
  if (lint) {
    const index = new Map([[lintStates[0]!, 0]]), rows: number[] = [];
    for (let position = 0; position < lintStates.length; position++) {
      for (let token = 0; token < size; token++) {
        const target = token === blank ? -1 : lintStep(lintStates[position]!, lint[token]!);
        if (target < 0) { rows.push(-1); continue; }
        let id = index.get(target);
        if (id === undefined) { id = lintStates.length; index.set(target, id); lintStates.push(target); }
        rows.push(id);
      }
    }
    lintNext = Int32Array.from(rows);
  }
  const count = lintStates.length, states = 3 * count;
  const next = new Int16Array(states * size).fill(-1);
  for (let a = 0; a < 3; a++) for (let s = 0; s < count; s++) {
    const row = (a * count + s) * size;
    for (let token = 0; token < size; token++) {
      const target = annotation[a * size + token]!, lintTarget = lintNext[s * size + token]!;
      if (target >= 0 && lintTarget >= 0) next[row + token] = target * count + lintTarget;
    }
  }
  const accept = new Uint8Array(states), acceptTerminal = new Uint8Array(states);
  lintStates.forEach((state, s) => {
    accept[s] = 1;
    acceptTerminal[s] = !lint || state >> 2 === K_START || (state & 2) !== 0 ? 1 : 0;
  });
  return { vocabularySize: size, blank, states, next, accept, acceptTerminal };
}

/** IEEE half -> float (exact). */
export function float16ToFloat32(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1, exponent = (bits >> 10) & 0x1f, mantissa = bits & 0x3ff;
  if (exponent === 0) return sign * mantissa * 2 ** -24;
  if (exponent === 0x1f) return mantissa ? NaN : sign * Infinity;
  return sign * (1024 + mantissa) * 2 ** (exponent - 25);
}

/** Row-major [frames, V] scores: float32 values, or raw IEEE half bits (ORT float16 output). */
export type E2EScores = Float32Array | Uint16Array;

/** fp32(scores[0:frames]) + bias, as float32 (numpy `log_probs.astype(float32) + bias`). */
export function biasedScores(scores: E2EScores, frames: number, size: number, bias?: Float32Array): Float32Array {
  const count = frames * size;
  if (scores.length < count) throw new Error(`Score tensor has ${scores.length} values, expected >= ${count}`);
  const out = new Float32Array(count);
  if (scores instanceof Uint16Array) for (let i = 0; i < count; i++) out[i] = float16ToFloat32(scores[i]!);
  else out.set(scores.subarray(0, count));
  if (bias) {
    if (bias.length !== size) throw new Error('Decode bias length differs from the vocabulary');
    for (let i = 0; i < count; i++) out[i] = Math.fround(out[i]! + bias[i % size]!);
  }
  return out;
}

/** e2e_constrained.grammatical: whether the collapsed CTC output of per-frame labels is accepted by the grammar
 * (`terminal`: as a whole row). */
export function e2eGrammatical(labels: ArrayLike<number>, grammar: E2EGrammar, terminal = false): boolean {
  const { vocabularySize: size, blank, next } = grammar;
  let state = START;
  for (let t = 0; t < labels.length; t++) {
    const label = labels[t]!;
    if (label === blank || t > 0 && label === labels[t - 1]) continue;
    state = next[state * size + label]!;
    if (state < 0) return false;
  }
  return e2eFinal(grammar, terminal)[state] === 1;
}

/** e2e_constrained.accepts: whether a collapsed token sequence is accepted. */
export function e2eAccepts(ids: ArrayLike<number>, grammar: E2EGrammar, terminal = false): boolean {
  let state = START;
  for (let i = 0; i < ids.length; i++) {
    state = grammar.next[state * grammar.vocabularySize + ids[i]!]!;
    if (state < 0) return false;
  }
  return e2eFinal(grammar, terminal)[state] === 1;
}

/** Per-frame labels of the canonical best grammatical CTC path: the frame argmax (first index on ties) whenever its
 * collapsed output is grammatical (it is then a maximum-score grammatical path), otherwise the exact constrained DP. */
export function constrainedLabels(scores: E2EScores, frames: number, grammar: E2EGrammar, bias?: Float32Array,
  terminal = false): Int32Array {
  const { vocabularySize: size, blank, next, states } = grammar;
  if (!frames) return new Int32Array(0);
  const values = biasedScores(scores, frames, size, bias);
  const greedy = new Int32Array(frames);
  for (let t = 0, row = 0; t < frames; t++, row += size) {
    let best = 0;
    for (let token = 1; token < size; token++) if (values[row + token]! > values[row + best]!) best = token;
    greedy[t] = best;
  }
  if (e2eGrammatical(greedy, grammar, terminal)) return greedy;
  const width = states * size;
  let state = new Float32Array(width).fill(NEG);
  let fresh = new Float32Array(width);
  // Back pointer g * V + v of each frame's (g, v); `width` marks a path start. Unreached entries are never followed.
  const back = width < 0x10000 ? new Uint16Array(frames * width) : new Int32Array(frames * width);
  const top = new Int32Array(states), second = new Int32Array(states);
  for (let t = 0; t < frames; t++) {
    const frame = t * size, source = t * width;
    if (t === 0) {
      fresh.fill(NEG);
      fresh[START * size + blank] = values[blank]!;
      back[source + START * size + blank] = width;
      for (let token = 0; token < size; token++) {
        const g = next[START * size + token]!;
        if (g >= 0) {
          fresh[g * size + token] = values[token]!;
          back[source + g * size + token] = width;
        }
      }
    } else {
      // Same label continues (no emission): blank->blank or a repeated non-blank token.
      for (let g = 0; g < states; g++) {
        const row = g * size;
        for (let v = 0; v < size; v++) {
          fresh[row + v] = Math.fround(state[row + v]! + values[frame + v]!);
          back[source + row + v] = row + v;
        }
      }
      for (let g = 0; g < states; g++) {
        const row = g * size;
        // argmax (first index) and the two leading entries of a stable descending sort.
        let first = 0;
        for (let v = 1; v < size; v++) if (state[row + v]! > state[row + first]!) first = v;
        let runner = first === 0 ? 1 : 0;
        for (let v = 0; v < size; v++) if (v !== first && state[row + v]! > state[row + runner]!) runner = v;
        top[g] = first; second[g] = runner;
      }
      // Blank after anything: no emission, state unchanged.
      for (let g = 0; g < states; g++) {
        const row = g * size;
        const value = Math.fround(state[row + top[g]!]! + values[frame + blank]!);
        if (value > fresh[row + blank]!) {
          fresh[row + blank] = value;
          back[source + row + blank] = row + top[g]!;
        }
      }
      // Emit a new token l from (g, prev != l) into next[g, l], for live states g in ascending order.
      for (let g = 0; g < states; g++) {
        const row = g * size, best = top[g]!, runnerUp = second[g]!;
        if (!(state[row + best]! > NEG / 2)) continue;
        for (let token = 0; token < size; token++) {
          const h = next[row + token]!;
          if (h < 0) continue;
          const prev = token === best ? runnerUp : best;
          const value = Math.fround(state[row + prev]! + values[frame + token]!);
          if (value > fresh[h * size + token]!) {
            fresh[h * size + token] = value;
            back[source + h * size + token] = row + prev;
          }
        }
      }
    }
    const swap = state; state = fresh; fresh = swap;
  }
  const final = e2eFinal(grammar, terminal);
  let endState = -1, end = 0, endValue = -Infinity;
  for (let g = 0; g < states; g++) {
    if (!final[g]) continue;
    for (let v = 0; v < size; v++) {
      if (state[g * size + v]! > endValue) { endState = g; end = v; endValue = state[g * size + v]!; }
    }
  }
  if (endState < 0 || endValue <= NEG / 2) throw new Error('No grammatical CTC path exists');
  const labels = new Int32Array(frames);
  let g = endState, v = end;
  for (let t = frames - 1; t >= 0; t--) {
    labels[t] = v;
    const code = back[t * width + g * size + v]!;
    if (code === width) break;
    g = Math.floor(code / size); v = code % size;
  }
  return labels;
}

export interface E2EPath {
  /** Emitted token ids in order. */
  ids: number[];
  /** Inclusive [first, last] frame of each emitted token. */
  runs: Array<[number, number]>;
}

/** CTC collapse: emitted ids and each emission's frame run (e2e_tag_model.greedy_paths). */
export function pathFromLabels(labels: ArrayLike<number>, blank: number): E2EPath {
  const ids: number[] = [], runs: Array<[number, number]> = [];
  let previous = blank;
  for (let frame = 0; frame < labels.length; frame++) {
    const label = labels[frame]!;
    if (label !== blank) {
      if (label !== previous) { ids.push(label); runs.push([frame, frame]); }
      else runs[runs.length - 1]![1] = frame;
    }
    previous = label;
  }
  return { ids, runs };
}
