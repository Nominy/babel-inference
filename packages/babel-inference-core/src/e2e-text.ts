// Exact ports of the e2e-tag text contract (babel_experiment/scripts):
// - E2ETokenizer.decode / words / group_units / unit_texts (e2e_tag_model.py)
// - e2e_skaz.render_units (SKAZ written forms via the production ru_numerals mirrors)
// - unit_probabilities + hypothesis_record rounding, spans_from_probs (evaluate_e2e_tag.py)
// - render (e2e_tag_text.py)
import { e2eHalfHourClock, e2eNumeralDigits, e2eOrdinalSuffix, type E2ETextResources } from './e2e-numerals';

/** Python str.isspace() characters (str.split() / re `\s` for str patterns). */
export const PY_SPACE = '\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000';
const PY_SPLIT = new RegExp(`[${PY_SPACE}]+`, 'u');
const PY_STRIP = new RegExp(`^[${PY_SPACE}]+|[${PY_SPACE}]+$`, 'gu');

/** Python `text.split()`. */
export function pySplit(text: string): string[] {
  return text.split(PY_SPLIT).filter(Boolean);
}

/** Python `text.strip()`. */
export function pyStrip(text: string): string {
  return text.replace(PY_STRIP, '');
}

export interface E2ETokenizer {
  /** Decoded string of every class id except blank: SentencePiece pieces with ▁ as space (unk = ⁇), then specials. */
  strings: readonly string[];
  wordStart: Uint8Array;
  specialIds: ReadonlyMap<string, number>;
  squareIds: ReadonlySet<number>;
  curlyOpenIds: ReadonlySet<number>;
  closeId: number;
  spaceId: number;
}

export function e2eTokenizer(options: {
  pieces: readonly string[]; pieceIsWordStart: readonly boolean[]; specialTokens: readonly string[];
  squareTokens: readonly string[]; curlyOpeners: readonly string[]; curlyClose: string; spaceId: number;
}): E2ETokenizer {
  const strings = [...options.pieces, ...options.specialTokens];
  const special = new Map(options.specialTokens.map((token, index) => [token, options.pieces.length + index]));
  const id = (token: string): number => {
    const value = special.get(token);
    if (value === undefined) throw new Error(`Unknown special token ${token}`);
    return value;
  };
  if (options.pieceIsWordStart.length !== options.pieces.length) throw new Error('Word-start flags differ from pieces');
  const wordStart = new Uint8Array(strings.length);
  options.pieceIsWordStart.forEach((flag, index) => { wordStart[index] = flag ? 1 : 0; });
  return {
    strings, wordStart, specialIds: special, squareIds: new Set(options.squareTokens.map(id)), curlyOpenIds: new Set(options.curlyOpeners.map(id)),
    closeId: id(options.curlyClose), spaceId: options.spaceId,
  };
}

/** `" ".join("".join(strings).split())` over ids[start:end]. */
export function e2eDecode(tokenizer: E2ETokenizer, ids: readonly number[], start = 0, end = ids.length): string {
  let text = '';
  for (let i = start; i < end; i++) text += tokenizer.strings[ids[i]!]!;
  return pySplit(text).join(' ');
}

/** Non-empty word token ranges; a square tag is a word of its own (with a standalone ▁ directly before it). */
export function e2eWords(tokenizer: E2ETokenizer, ids: readonly number[]): Array<[number, number]> {
  const ranges: Array<[number, number]> = [];
  let start: number | null = null;
  for (let position = 0; position < ids.length; position++) {
    const index = ids[position]!;
    if (tokenizer.squareIds.has(index)) {
      if (start !== null && position - 1 === start && ids[start] === tokenizer.spaceId) ranges.push([start, position + 1]);
      else {
        if (start !== null) ranges.push([start, position]);
        ranges.push([position, position + 1]);
      }
      start = null;
      continue;
    }
    if (start === null || tokenizer.wordStart[index]) {
      if (start !== null) ranges.push([start, position]);
      start = position;
    }
  }
  if (start !== null) ranges.push([start, ids.length]);
  return ranges.filter(([a, b]) => e2eDecode(tokenizer, ids, a, b) !== '');
}

const NUMERIC_SYMBOLS = new Set('%‰°₽$€+-−–—/:.,');
const UNIT_SIGNS = new Set(['%', '‰', '°', '₽', '$', '€', '-', '−', '–', '—']);
const DIGIT = /\p{Nd}/u;
const ALNUM = /[\p{L}\p{N}]/u;

function numericWord(word: string): boolean {
  const core = word.replace(/[,.;:!?…]+$/u, '');
  const chars = Array.from(core);
  return chars.length > 0 && chars.every(char => DIGIT.test(char) || NUMERIC_SYMBOLS.has(char))
    && (chars.some(char => DIGIT.test(char)) || UNIT_SIGNS.has(core));
}

function extendsNumeric(previous: string, current: string): boolean {
  const punctuationOnly = current !== '' && !Array.from(current).some(char => ALNUM.test(char));
  return (numericWord(current) || punctuationOnly) && numericWord(previous)
    && (Array.from(previous).some(char => DIGIT.test(char)) || punctuationOnly);
}

/** A word that can be the explicit written form of a curly annotation (e2e_tag_model.EXPLICIT_WRITTEN; `\W` = Python str `\W`). */
const EXPLICIT_WRITTEN = /[0-9A-Za-z%°$€₽№/]|^[А-ЯЁ]{2,}[^\p{L}\p{N}_]*$/u;

/** Hypothesis unit token ranges (E2ETokenizer.group_units). */
export function e2eGroupUnits(tokenizer: E2ETokenizer, ids: readonly number[]): Array<[number, number]> {
  const units: Array<{ start: number; end: number; kind: 0 | 1 | 2; text: string }> = [];
  let inCurly = false;
  for (const [start, end] of e2eWords(tokenizer, ids)) {
    const wordIds = ids.slice(start, end);
    const text = e2eDecode(tokenizer, wordIds);
    if (inCurly && units.length) {
      units[units.length - 1]!.end = end;
      if (wordIds.includes(tokenizer.closeId)) inCurly = false;
      continue;
    }
    if (wordIds.some(index => tokenizer.squareIds.has(index))) {
      units.push({ start, end, kind: 1, text });
      continue;
    }
    const opens = wordIds.flatMap((index, k) => tokenizer.curlyOpenIds.has(index) ? [k] : []);
    if (!opens.length) {
      units.push({ start, end, kind: 0, text });
      continue;
    }
    const closes = wordIds.flatMap((index, k) => index === tokenizer.closeId ? [k] : []);
    inCurly = !closes.length || closes[closes.length - 1]! < opens[opens.length - 1]!;
    const glued = wordIds.slice(0, opens[0]).some(index => index !== tokenizer.spaceId);
    const last = units[units.length - 1];
    const previous = units[units.length - 2];
    const explicit = !!last && last.kind === 0 && (EXPLICIT_WRITTEN.test(last.text)
      || (!ALNUM.test(last.text) && !!previous && previous.kind === 0 && EXPLICIT_WRITTEN.test(previous.text)));
    if (glued || !last || !explicit) {
      units.push({ start, end, kind: 2, text });
      continue;
    }
    last.end = end;
    last.kind = 2;
    while (units.length >= 2 && units[units.length - 2]!.kind === 0
      && extendsNumeric(units[units.length - 2]!.text, units[units.length - 1]!.text)) {
      const merged = units.pop()!;
      units[units.length - 1]!.end = merged.end;
      units[units.length - 1]!.kind = 2;
    }
  }
  return units.map(unit => [unit.start, unit.end]);
}

export function e2eUnitTexts(tokenizer: E2ETokenizer, ids: readonly number[], ranges: ReadonlyArray<readonly [number, number]>): string[] {
  return ranges.map(([start, end]) => e2eDecode(tokenizer, ids, start, end));
}

// ----------------------------------------------------------------------------- SKAZ written forms (e2e_skaz.py)

const SKAZ_OPEN = '{СКАЗ:';
const SKAZ = new RegExp(`^([^\\n]*?)[${PY_SPACE}]*\\{СКАЗ:[${PY_SPACE}]*([^{}]*?)[${PY_SPACE}]*\\}([^\\n]*)$`, 'u');
const TAIL_PUNCT = /^(?:-{1,2}|[.,!?;:…"»)])+/u;
const WORD = /[\p{L}\p{Nl}\p{No}]+|\p{Nd}+/gu;
const MARKUP = /\{[^{}]*\}|\[[^[\]]*\]|<[^<>]*>/gu;

function firstWord(unit: string): string {
  return pySplit(unit.replace(MARKUP, ' ').replace(PY_STRIP, ''))[0] ?? '';
}

/** Python `int(digits)` re-grouped with spaces for runs of >= 5 digits (four-digit numbers stay ungrouped). */
function groupDigits(text: string): string {
  return text.replace(/[0-9]{5,}/g, run => run.replace(/^0+(?=[0-9])/, '').replace(/\B(?=(?:[0-9]{3})+$)/g, ' '));
}

/** e2e_skaz.written_form: digits (+ ordinal suffix) for a spoken numeral, undefined when the rules cannot spell it. */
export function e2eWrittenForm(spoken: string, nextUnit: string, resources: E2ETextResources): string | undefined {
  let digits = e2eNumeralDigits(Array.from(spoken.matchAll(WORD), match => match[0]), resources);
  if (digits === undefined) return undefined;
  if (/^[0-9]+$/.test(digits)) digits += e2eOrdinalSuffix(spoken, firstWord(nextUnit), resources);
  return groupDigits(digits);
}

/** e2e_skaz.render_unit: a bare `{СКАЗ: spoken}P` unit -> `written P {СКАЗ: spoken}`; others pass through. */
export function e2eRenderSkazUnit(unit: string, nextUnit: string, resources: E2ETextResources): string {
  if (!unit.startsWith(SKAZ_OPEN)) return unit;
  const match = SKAZ.exec(unit);
  if (!match) return unit;
  const spoken = match[2]!, tail = match[3]!;
  const punct = TAIL_PUNCT.exec(tail);
  const mark = punct ? punct[0] : '', rest = punct ? tail.slice(punct[0].length) : tail;
  const written = e2eWrittenForm(spoken, nextUnit, resources);
  if (written === undefined) return `${spoken}${mark}${rest}`;
  return `${written}${mark} ${SKAZ_OPEN} ${spoken}}${rest}`;
}

export function e2eRenderSkazUnits(units: readonly string[], resources: E2ETextResources): string[] {
  return units.map((unit, i) => e2eRenderSkazUnit(unit, units[i + 1] ?? '', resources));
}

const ISKAZH = new RegExp(`[${PY_SPACE}]*\\{ИСКАЖ:[^{}]*\\}`, 'gu');
const END_PUNCT = /(?:-{1,2}|[.,!?;:…"»)])+$/u;

/** e2e_skaz.strip_iskazh: ИСКАЖ annotations are not part of the acoustic targets. */
export function e2eStripIskazh(unit: string): string {
  return unit.replace(ISKAZH, '');
}

const LLM_SKAZ = /([0-9]{1,3}(?: [0-9]{3})+\S*|\S+)(\s*)\{СКАЗ:\s*([^{}]*?)\s*\}(?=\s*(\S*))/gu;

/** Numeral consistency of LLM row text: in `written {СКАЗ: spoken}` the spoken words decide the digits. The decoder
 * usually writes the words right and the digits wrong (`1:30 {СКАЗ: полдевятого}`, `14-14 {СКАЗ: двенадцати
 * четырнадцати}`, `1 {СКАЗ: первая}`); the written form is recomputed with the CTC path's rules (e2eWrittenForm) plus
 * "пол<ordinal>" clock times and replaces digits that disagree. Kept as decoded: a written form without digits, words
 * the rules cannot spell, and a clock time whose hours the words name (`7:00 {СКАЗ: семь}`). Whether a numeral is
 * tagged at all stays the decoder's decision: no tag is added or removed.
 * (babel_experiment_runs/lfm3-data-efficient/m11/numeral_rule.py `fix`.) */
export function e2eLlmNumeralText(text: string, resources: E2ETextResources): string {
  return text.replace(LLM_SKAZ, (whole: string, written: string, gap: string, spoken: string, next: string) => {
    const mark = END_PUNCT.exec(written);
    const core = mark ? written.slice(0, mark.index) : written;
    if (!/[0-9]/.test(core)) return whole;
    const rule = e2eHalfHourClock(spoken, resources) ?? e2eWrittenForm(spoken, next, resources);
    if (rule === undefined || rule === core) return whole;
    if (/[0-9]{1,2}:[0-9]{2}/.test(core) && core.replaceAll(':00', '') === rule) return whole;
    return `${rule}${mark ? mark[0] : ''}${gap}{СКАЗ: ${spoken}}`;
  });
}

/** e2e_skaz.to_target: a surface unit -> its acoustic training unit; the written form of a SKAZ group is dropped
 * (`2, {СКАЗ: два}` -> `{СКАЗ: два},`) only when the written-form rules derive exactly that spelling from the spoken
 * words and the next target unit, so that e2eRenderSkazUnit restores it. */
export function e2eToTarget(unit: string, nextUnit: string, resources: E2ETextResources): string {
  unit = e2eStripIskazh(unit);
  const match = SKAZ.exec(unit);
  if (!match || !pyStrip(match[1]!)) return unit;
  const written = pyStrip(match[1]!), spoken = match[2]!, tail = match[3]!;
  const punct = END_PUNCT.exec(written);
  const core = punct ? written.slice(0, punct.index) : written, mark = punct ? punct[0] : '';
  if (!core || (tail && !mark) || e2eWrittenForm(spoken, nextUnit, resources) !== core) return unit;
  return `${SKAZ_OPEN} ${spoken}}${mark}${tail}`;
}

/** build_e2e_tag_corpus_v2.convert: target units right to left, each conditioned on the next target. */
export function e2eTargetUnits(units: readonly string[], resources: E2ETextResources): string[] {
  const targets = new Array<string>(units.length).fill('');
  for (let i = units.length - 1; i >= 0; i--) targets[i] = e2eToTarget(units[i]!, targets[i + 1] ?? '', resources);
  return targets;
}

// ----------------------------------------------------------------------------- angle spans (evaluate_e2e_tag.py)

/** numpy rint (round half to even). */
function rint(value: number): number {
  const floor = Math.floor(value), fraction = value - floor;
  if (fraction < 0.5) return floor;
  if (fraction > 0.5) return floor + 1;
  return floor % 2 === 0 ? floor : floor + 1;
}

/** float32 `np.round(x, 4)`. */
function round4(value: number): number {
  return Math.fround(rint(Math.fround(value * 10000)) / 10000);
}

/** Per-unit mean frame probability over [first frame of its first token, last frame of its last token], float32,
 * rounded to 4 decimals like hypothesis_record. probs: row-major [T, K]; result row-major [U, K]. */
export function e2eUnitProbabilities(probs: Float32Array, classes: number, runs: ReadonlyArray<readonly [number, number]>,
  ranges: ReadonlyArray<readonly [number, number]>): Float32Array {
  const out = new Float32Array(ranges.length * classes);
  const sum = new Float32Array(classes);
  ranges.forEach(([start, end], unit) => {
    const first = runs[start]![0], last = runs[end - 1]![1];
    sum.fill(0);
    for (let frame = first; frame <= last; frame++) {
      for (let k = 0; k < classes; k++) sum[k] = Math.fround(sum[k]! + probs[frame * classes + k]!);
    }
    const count = last - first + 1;
    for (let k = 0; k < classes; k++) out[unit * classes + k] = round4(Math.fround(sum[k]! / count));
  });
  return out;
}

export interface E2EAngleSpan { tag: string; start: number; end: number }

export function sortSpans(spans: E2EAngleSpan[], classes: readonly string[]): E2EAngleSpan[] {
  const order = (tag: string): number => { const index = classes.indexOf(tag); return index < 0 ? classes.length : index; };
  return spans.sort((a, b) => a.start - b.start || b.end - a.end || order(a.tag) - order(b.tag));
}

/** e2e_tag_text.QUOTE_CLASS: a quoted-speech span, rendered as ASCII double quotes instead of an angle tag. */
const E2E_QUOTE_CLASS = 'цитата';
// e2e_tag_text.QUOTE_GAP / QUOTE_MIN_UNITS / QUOTE_PEAK (validation-chosen quote-span cleanup).
const QUOTE_GAP = 3, QUOTE_MIN_UNITS = 2, QUOTE_PEAK = 0.9;

/** e2e_tag_text.quote_membership: units with p >= threshold, gaps of <= QUOTE_GAP units between positives filled, then
 * runs shorter than QUOTE_MIN_UNITS or without a unit >= QUOTE_PEAK dropped. Python compares float(p) with the float64
 * threshold/peak, so neither is rounded to float32 here. */
function quoteMembership(probs: readonly number[], threshold: number): boolean[] {
  const on = probs.map(value => value >= threshold);
  let previous = -1;
  for (let index = 0; index < on.length; index++) {
    if (!on[index]) continue;
    if (previous >= 0 && index - previous > 1 && index - previous <= QUOTE_GAP + 1) on.fill(true, previous, index);
    previous = index;
  }
  const out = new Array<boolean>(on.length).fill(false);
  for (let index = 0; index < on.length;) {
    if (!on[index]) { index++; continue; }
    let end = index;
    while (end < on.length && on[end]) end++;
    if (end - index >= QUOTE_MIN_UNITS && Math.max(...probs.slice(index, end)) >= QUOTE_PEAK) out.fill(true, index, end);
    index = end;
  }
  return out;
}

/** spans_from_probs (membership_from_probs + spans_from_membership): per class, contiguous member units. Membership is
 * float32 p >= float32 threshold, except quote_membership for the quote class. */
export function e2eSpansFromProbs(probs: Float32Array, unitCount: number, classes: readonly string[],
  thresholds: Readonly<Record<string, number>>): E2EAngleSpan[] {
  const spans: E2EAngleSpan[] = [];
  classes.forEach((tag, k) => {
    const column = Array.from({ length: unitCount }, (_, unit) => probs[unit * classes.length + k]!);
    const threshold = Math.fround(thresholds[tag]!);
    const member = tag === E2E_QUOTE_CLASS ? quoteMembership(column, thresholds[tag]!) : column.map(value => value >= threshold);
    let start: number | null = null;
    for (let unit = 0; unit <= unitCount; unit++) {
      const inside = unit < unitCount && member[unit]!;
      if (inside && start === null) start = unit;
      else if (!inside && start !== null) { spans.push({ tag, start, end: unit }); start = null; }
    }
  });
  return sortSpans(spans, classes);
}

export function mergeIntervals(intervals: Array<[number, number]>): Array<[number, number]> {
  const merged: Array<[number, number]> = [];
  for (const [start, end] of [...intervals].sort((a, b) => a[0] - b[0] || a[1] - b[1])) {
    const last = merged[merged.length - 1];
    if (last && start <= last[1]) last[1] = Math.max(last[1], end);
    else merged.push([start, end]);
  }
  return merged;
}

function normalizeSpans(spans: readonly E2EAngleSpan[], unitCount: number, classes: readonly string[]): E2EAngleSpan[] {
  const byClass = new Map<string, Array<[number, number]>>();
  for (const span of spans) {
    if (!classes.includes(span.tag)) throw new Error(`Unsupported angle class: ${span.tag}`);
    if (!(0 <= span.start && span.start <= span.end && span.end <= unitCount)) throw new Error(`Span outside 0..${unitCount}`);
    if (span.end > span.start) {
      if (!byClass.has(span.tag)) byClass.set(span.tag, []);
      byClass.get(span.tag)!.push([span.start, span.end]);
    }
  }
  return sortSpans([...byClass].flatMap(([tag, intervals]) => mergeIntervals(intervals).map(([start, end]) => ({ tag, start, end }))), classes);
}

const CLOSE_BEFORE = /(?<!\.)[.,:;]+$/u;
const SQUARE_UNIT = /^\[[^[\]]+\]$/u;

/** e2e_tag_text.close_quote: `"` before a trailing `.`/`,`/`:`/`;` run, after `?`/`!`/`--`/`...`. */
function closeQuote(unit: string): string {
  if (unit.endsWith('...')) return unit + '"';
  const match = CLOSE_BEFORE.exec(unit);
  return match ? unit.slice(0, match.index) + '"' + unit.slice(match.index) : unit + '"';
}

/** e2e_tag_text.render_quotes: `"` inserted for every quote span; span edges on square-tag units move inward and
 * spans left without text are dropped. */
function renderQuotes(units: readonly string[], spans: readonly E2EAngleSpan[]): string[] {
  const out = [...units];
  for (const span of spans) {
    if (span.tag !== E2E_QUOTE_CLASS) continue;
    let start = span.start, end = span.end;
    while (start < end && SQUARE_UNIT.test(units[start]!)) start++;
    while (end > start && SQUARE_UNIT.test(units[end - 1]!)) end--;
    if (start < end) {
      out[start] = '"' + out[start]!;
      out[end - 1] = closeQuote(out[end - 1]!);
    }
  }
  return out;
}

/** e2e_tag_text.render: quote spans become `"…"` (inside any angle tags); the remaining units are joined with spaces,
 * each angle span's run wrapped in balanced `<tag>…</tag>`. */
export function e2eRenderTagged(units: readonly string[], spans: readonly E2EAngleSpan[], classes: readonly string[],
  attributes: Readonly<Record<string, string>>): string {
  const all = normalizeSpans(spans, units.length, classes);
  units = renderQuotes(units, all);
  const normalized = all.filter(span => span.tag !== E2E_QUOTE_CLASS);
  const order = (tag: string): number => classes.indexOf(tag);
  const openTag = (tag: string): string => Object.hasOwn(attributes, tag) ? `<${tag}="${attributes[tag]}">` : `<${tag}>`;
  const closeTag = (tag: string): string => `</${tag}>`;
  const pieces: string[] = [];
  let stack: Array<[string, number]> = [];
  units.forEach((unit, index) => {
    const active = new Map<string, number>();
    for (const span of normalized) if (span.start <= index && index < span.end) active.set(span.tag, span.end);
    const cut = stack.findIndex(([tag, end]) => active.get(tag) !== end);
    let reopen: Array<[string, number]> = [];
    if (cut >= 0) {
      pieces[pieces.length - 1] += stack.slice(cut).reverse().map(([tag]) => closeTag(tag)).join('');
      reopen = stack.slice(cut).filter(([tag, end]) => active.get(tag) === end);
      stack = stack.slice(0, cut);
    }
    const opened = new Set(stack.map(([tag]) => tag));
    const starting: Array<[string, number]> = [...reopen, ...[...active].filter(([tag, end]) => !opened.has(tag)
      && !reopen.some(([t, e]) => t === tag && e === end))];
    starting.sort((a, b) => b[1] - a[1] || order(a[0]) - order(b[0]));
    stack.push(...starting);
    pieces.push(starting.map(([tag]) => openTag(tag)).join('') + unit);
  });
  if (stack.length) pieces[pieces.length - 1] += [...stack].reverse().map(([tag]) => closeTag(tag)).join('');
  return pieces.join(' ');
}
