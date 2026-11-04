// LLM literal rows (Babel markup as the text decoder writes it) -> surface units for CTC force alignment and display.
// parseE2ELiteral is an exact port of babel_experiment/scripts/e2e_tag_text.parse_surface (units, spans, issues) that
// also keeps every unit's verbatim source range and every angle-tag pair, so the row text itself is what users see:
// a whole row renders as its exact LLM text, an interval of units as its verbatim source with balanced angle tags.
// e2eLiteralTargetUnits continues the corpus chain (strip_iskazh, to_target right to left, glue_lone_quotes,
// strip_quotes) to the acoustic target units of the CTC head, one per row unit; alignE2ELiteral times the units on
// cached CTC frames.
// Golden parity: tests/local-e2e-encode.test.ts.
import { E2ETargetEncodingError, e2eCheckedEncode, e2eEncodeUnits, e2eGlueLoneQuotes, e2eStripQuotes, type E2ETargetEncoder } from './e2e-encode';
import { alignE2EPositions } from './e2e-lm';
import { PY_SPACE, e2eTargetUnits, mergeIntervals, pySplit, pyStrip, sortSpans, type E2EAngleSpan } from './e2e-text';
import type { E2ETextResources } from './e2e-numerals';

export interface E2ELiteralVocabulary {
  readonly squareTags: readonly string[];
  readonly squareCatchAll: string;
  readonly angleClasses: readonly string[];
}

/** A source range [start, end) in UTF-16 code units of the row text. */
type Range = [number, number];

export interface E2ELiteralUnit {
  /** Canonical unit (parse_surface): canonical square tags, `{СКАЗ: words}` groups with their written form merged. */
  text: string;
  /** Verbatim source range of the unit. */
  source: Range;
}

/** One matched angle-tag pair (any tag name, supported or not): units [start, end) in parse order. */
export interface E2ELiteralPair {
  name: string;
  start: number;
  end: number;
  open: Range;
  close: Range;
}

export interface E2ELiteralParse {
  text: string;
  units: E2ELiteralUnit[];
  /** parse_surface spans: supported classes, empty spans dropped, same-class spans merged, sorted. */
  spans: E2EAngleSpan[];
  issues: Record<string, number>;
  pairs: E2ELiteralPair[];
  /** Source ranges of angle tags and `{{comments}}`: markup, never unit text. */
  markup: Range[];
}

/** Units after glue_lone_quotes (one per CTC target unit); `surface` is the verbatim source text of each. */
export interface E2ELiteralRow {
  text: string;
  units: Array<{ surface: string; source: Range }>;
  pairs: E2ELiteralPair[];
  markup: Range[];
}

/** A literal row with its parse: row unit k covers parse units [groups[k][0], groups[k][1]). */
export interface E2ELiteralParsedRow extends E2ELiteralRow {
  parse: E2ELiteralParse;
  groups: Array<[number, number]>;
}

const S = PY_SPACE;
// e2e_tag_text._LEXER (re.IGNORECASE); every character belongs to exactly one token.
const LEXER = new RegExp(
  '(?<comment>\\{\\{[^{}]*\\}\\})' +
  `|(?<curly>\\{[${S}]*(?<kind>СКАЗ|ИСКАЖ)[${S}]*:(?<content>[^{}]*)\\})` +
  '|(?<square>\\[(?<label>[^\\[\\]\\r\\n]+)\\])' +
  '|(?<angle><(?<close>/?)(?<tag>[^<>\\r\\n/][^<>\\r\\n]*)>)' +
  `|(?<space>[${S}]+)` +
  `|(?<text>[^${S}\\[<{]+|[\\[<{])`, 'giu');
// asr_eval.SPOKEN_FORM_RE / DISTORTED_FORM_RE: Python `\d` = \p{Nd}, `[^\W\d_]` = letters and non-decimal numerics.
const WORD_CHARS = '\\p{L}\\p{Nl}\\p{No}';
const SPOKEN_FORM = new RegExp(`(?:\\p{Nd}[\\p{Nd}${S}:/.,%\\-]*|[${WORD_CHARS}]+)[${S}]*\\{[${S}]*СКАЗ[${S}]*:[${S}]*([^{}]+)\\}`, 'giu');
const DISTORTED_FORM = new RegExp(`[${WORD_CHARS}]+(?:-[${WORD_CHARS}]+)*[${S}]*\\{[${S}]*ИСКАЖ[${S}]*:[${S}]*([^{}]+)\\}`, 'giu');

/** e2e_tag_text._label: NFKC, stripped, case-folded. */
function label(text: string): string {
  return pyStrip(text.normalize('NFKC')).toLowerCase();
}

interface ParseUnit { text: string; start: number; end: number; kind: 'text' | 'square' | 'curly' }
interface Marker { position: number; close: boolean; name: string; supported: boolean; source: Range }

/** e2e_tag_text.parse_surface, keeping source ranges. Never throws. */
export function parseE2ELiteral(content: string, vocabulary: E2ELiteralVocabulary): E2ELiteralParse {
  const issues: Record<string, number> = {}, count = (issue: string, by = 1) => { issues[issue] = (issues[issue] ?? 0) + by; };
  const units: ParseUnit[] = [], markers: Marker[] = [], markup: Range[] = [];
  const formStarts = new Map<number, number>();
  for (const regex of [DISTORTED_FORM, SPOKEN_FORM]) { // spoken wins when both end at the same group
    for (const match of content.matchAll(regex)) formStarts.set(match.index + match[0].length, match.index);
  }
  let token = '', tokenStart = 0, tokenEnd = 0;
  const flush = () => {
    if (!token) return;
    if (token.includes('{') || token.includes('}')) count('stray_brace');
    const last = units[units.length - 1];
    if (last && last.kind === 'curly' && last.end === tokenStart) { last.text += token; last.end = tokenEnd; }
    else units.push({ text: token, start: tokenStart, end: tokenEnd, kind: 'text' });
    token = '';
  };
  let cursor = 0;
  for (const match of content.matchAll(LEXER)) {
    const groups = match.groups!, start = match.index, end = start + match[0].length;
    if (start !== cursor) throw new Error('Literal lexer skipped source text.');
    cursor = end;
    if (groups.text !== undefined) {
      if (!token) tokenStart = start;
      token += match[0];
      tokenEnd = end;
      continue;
    }
    flush();
    if (groups.comment !== undefined) {
      count('comment_removed');
      markup.push([start, end]);
    } else if (groups.square !== undefined) {
      const raw = label(groups.label!), tag = vocabulary.squareTags.includes(raw) ? raw : vocabulary.squareCatchAll;
      if (tag !== raw) count('square_catch_all');
      units.push({ text: `[${tag}]`, start, end, kind: 'square' });
    } else if (groups.angle !== undefined) {
      markup.push([start, end]);
      // The attribute (`="EN"`) stays in the verbatim tag; parse_surface keeps only the class name.
      const tag = pyStrip(label(groups.tag!).split('=', 1)[0]!);
      const supported = vocabulary.angleClasses.includes(tag);
      if (!supported) count('unsupported_angle_removed');
      markers.push({ position: units.length, close: Boolean(groups.close), name: tag, supported, source: [start, end] });
    } else if (groups.curly !== undefined) {
      const curly = `{${groups.kind!.toUpperCase()}: ${pySplit(groups.content!).join(' ')}}`;
      const formStart = formStarts.get(end);
      let covered = 0;
      if (formStart !== undefined) {
        while (covered < units.length && units[units.length - 1 - covered]!.end > formStart &&
            units[units.length - 1 - covered]!.kind !== 'square') covered++;
      }
      if (covered === 0) covered = units.length && units[units.length - 1]!.kind !== 'square' ? 1 : 0;
      if (covered === 0) { count('orphan_curly'); continue; }
      const first = units.length - covered;
      for (const marker of markers) { // a span edge inside the merged unit widens to the unit
        if (first < marker.position && marker.position <= units.length) {
          marker.position = marker.close ? first + 1 : first;
          if (marker.supported) count('angle_span_snapped');
        }
      }
      const merged = units.splice(first);
      units.push({ text: [...merged.map(unit => unit.text), curly].join(' '), start: merged[0]!.start, end, kind: 'curly' });
    }
  }
  flush();
  if (cursor !== content.length) throw new Error('Literal lexer skipped source text.');

  // Stack matching per name (supported tags give parse_surface's spans; all tags give the render pairs).
  const pairs: E2ELiteralPair[] = [], raw: Array<[string, number, number]> = [];
  for (const supported of [true, false]) {
    const stack: Marker[] = [];
    for (const marker of markers) {
      if (supported && !marker.supported) continue;
      if (!marker.close) { stack.push(marker); continue; }
      let index = -1;
      for (let k = stack.length - 1; k >= 0; k--) if (stack[k]!.name === marker.name) { index = k; break; }
      if (index < 0) { if (supported) count('angle_unmatched_close'); continue; }
      if (supported && index !== stack.length - 1) count('angle_crossing');
      const [opened] = stack.splice(index, 1);
      if (supported) raw.push([marker.name, opened!.position, marker.position]);
      else pairs.push({ name: marker.name, start: opened!.position, end: marker.position, open: opened!.source, close: marker.source });
    }
    if (supported && stack.length) count('angle_unclosed', stack.length);
  }
  const spans: E2EAngleSpan[] = [];
  for (const name of vocabulary.angleClasses) {
    const intervals = raw.filter(([tag]) => tag === name).map(([, start, end]) => [start, end] as [number, number]);
    const empty = intervals.filter(([start, end]) => end <= start).length;
    if (empty) count('angle_empty_span_dropped', empty);
    const merged = mergeIntervals(intervals.filter(([start, end]) => end > start));
    if (merged.length < intervals.length - empty) count('angle_same_class_merged', intervals.length - empty - merged.length);
    spans.push(...merged.map(([start, end]) => ({ tag: name, start, end })));
  }
  return { text: content, units: units.map(unit => ({ text: unit.text, source: [unit.start, unit.end] })),
    spans: sortSpans(spans, vocabulary.angleClasses), issues, pairs, markup };
}

/** Parse + glue_lone_quotes (decided on the parse units, whose quotes to_target never changes): one unit per CTC
 * target unit, pairs re-indexed like build_e2e_tag_corpus_v3 shifts spans. */
export function e2eLiteralRow(text: string, vocabulary: E2ELiteralVocabulary): E2ELiteralParsedRow {
  const parse = parseE2ELiteral(text, vocabulary);
  const { sources, removed } = e2eGlueLoneQuotes(parse.units.map(unit => unit.text));
  const units = sources.map(([first, last]) => {
    const source: Range = [parse.units[first]!.source[0], parse.units[last - 1]!.source[1]];
    return { surface: text.slice(source[0], source[1]), source };
  });
  const pairs = parse.pairs.map(pair => {
    let { start, end } = pair;
    for (const index of removed) { start -= Number(start > index); end -= Number(end > index); }
    return { ...pair, start, end };
  });
  return { text, units, pairs, markup: parse.markup, parse, groups: sources };
}

/** strip_iskazh + to_target right to left over the parse units, joined per row unit. Gluing the target units again
 * would diverge from the row: strip_iskazh can leave a parse unit of quotes only (`"{ИСКАЖ: x}` -> `"`). */
function rowTargetUnits(row: E2ELiteralParsedRow, resources: E2ETextResources): string[] {
  const targets = e2eTargetUnits(row.parse.units.map(unit => unit.text), resources);
  return row.groups.map(([first, last]) => targets.slice(first, last).join(''));
}

/** The acoustic target units of a literal row, one per row unit: the corpus chain (strip_iskazh, to_target, glue_lone_quotes,
 * strip_quotes) with the row's own quote glue. Throws E2ETargetEncodingError for a unit of quotation marks only. */
export function e2eLiteralTargetUnits(row: E2ELiteralParsedRow, resources: E2ETextResources): string[] {
  return e2eStripQuotes(rowTargetUnits(row, resources));
}

/** CTC targets per row unit. The exact checked encoding of the whole row when it is representable; otherwise each unit
 * on its own: its checked encoding, else its plain encoding, else its encoding with the characters outside the CTC
 * alphabet removed, else the blank class (the unit then occupies at least one frame between its neighbours). Units
 * on any but the first path are reported as approximate. A unit of quotation marks only aligns on a blank. */
export function e2eLiteralUnitTargets(encoder: E2ETargetEncoder, row: E2ELiteralParsedRow,
  resources: E2ETextResources): { ids: number[][]; approximate: number[] } {
  try {
    const { ids, ranges } = e2eCheckedEncode(encoder, e2eLiteralTargetUnits(row, resources));
    return { ids: ranges.map(([start, end]) => ids.slice(start, end)), approximate: [] };
  } catch (error) {
    if (!(error instanceof E2ETargetEncodingError)) throw error;
  }
  const targets = rowTargetUnits(row, resources).map(unit => unit.replaceAll('"', '')), approximate: number[] = [];
  const ids = targets.map((unit, index) => {
    if (unit) {
      try { return e2eCheckedEncode(encoder, [unit]).ids; } catch (error) { if (!(error instanceof E2ETargetEncodingError)) throw error; }
    }
    approximate.push(index);
    const representable = [...unit].filter(char => !encoder.encodeWord(char).includes(encoder.unkId)).join('');
    for (const candidate of unit ? [unit, representable] : []) {
      try {
        const encoded = e2eEncodeUnits(encoder, [candidate]).ids;
        if (encoded.length) return encoded;
      } catch (error) { if (!(error instanceof E2ETargetEncodingError)) throw error; }
    }
    return [encoder.blankId];
  });
  return { ids, approximate };
}

export interface E2ELiteralAlignment {
  /** Window frames [startFrame, endFrame) per unit: monotone and non-overlapping; at least one frame each, unless the
   * window has fewer frames than the row has units (then some units are empty instants between their neighbours). */
  frames: Array<[number, number]>;
  alignment: 'ctc' | 'uniform';
}

/** Units of one row on its CTC window (float32 log-probs [frames, classes]): a unit spans its first token's first
 * Viterbi frame to its last token's last frame (lfm3_heads.unit_times). Without a finite alignment, the units split
 * the row's own frames `own` (or, if fewer than the units, the whole window) evenly; a window with fewer frames than
 * units (a few-millisecond row the decoder still wrote words for) has no alignment, and its split leaves some units
 * empty. */
export function alignE2ELiteral(scores: Float32Array, frames: number, classes: number, blank: number,
  unitIds: readonly (readonly number[])[], own: readonly [number, number]): E2ELiteralAlignment {
  const ids = unitIds.flat(), unitOf = unitIds.flatMap((unit, index) => unit.map(() => index));
  if (unitIds.length <= frames) try {
    const positions = alignE2EPositions(scores, frames, classes, blank, ids);
    const result = unitIds.map((): [number, number] => [-1, -1]);
    positions.forEach((position, frame) => {
      if (position < 0) return;
      const span = result[unitOf[position]!]!;
      if (span[0] < 0) span[0] = frame;
      span[1] = frame + 1;
    });
    if (result.every(([start]) => start >= 0)) return { frames: result, alignment: 'ctc' };
  } catch (error) {
    if (!(error instanceof Error) || !/no finite CTC alignment|no CTC frames/.test(error.message)) throw error;
  }
  const [first, end] = own[1] - own[0] >= unitIds.length ? own : [0, frames], length = end - first, count = unitIds.length;
  return { frames: unitIds.map((_, k): [number, number] => [first + Math.floor(k * length / count), first + Math.floor((k + 1) * length / count)]),
    alignment: 'uniform' };
}

function stripMarkup(row: E2ELiteralRow, start: number, end: number): string {
  let text = '', cursor = start;
  for (const [from, to] of row.markup) {
    if (to <= cursor || from >= end) continue;
    text += row.text.slice(cursor, Math.max(cursor, from));
    cursor = Math.max(cursor, to);
  }
  return text + row.text.slice(cursor, Math.max(cursor, end));
}

/** Units [start, end) of one row. The whole row is its exact source text; any other interval is the verbatim source
 * of its units and the gaps between them, markup removed, with every angle pair that covers units of the interval
 * re-applied from its own source tags: opened before its first unit in the interval, closed after its last, and
 * closed/reopened around the inner end of a crossing pair, so tags are always balanced. */
export function renderE2ELiteralUnits(row: E2ELiteralRow, start: number, end: number): string {
  if (start >= end) return '';
  if (start === 0 && end === row.units.length) return row.text;
  const active = row.pairs.filter(pair => pair.end > pair.start && pair.start < end && pair.end > start)
    .map((pair, order) => ({ pair, order }))
    .sort((a, b) => Math.max(a.pair.start, start) - Math.max(b.pair.start, start) || a.pair.start - b.pair.start ||
      b.pair.end - a.pair.end || a.order - b.order)
    .map(({ pair }) => pair);
  const open = (pair: E2ELiteralPair) => row.text.slice(pair.open[0], pair.open[1]);
  const close = (pair: E2ELiteralPair) => row.text.slice(pair.close[0], pair.close[1]);
  let text = '', stack: E2ELiteralPair[] = [], reopen: E2ELiteralPair[] = [];
  for (let index = start; index < end; index++) {
    const unit = row.units[index]!;
    if (index > start) text += stripMarkup(row, row.units[index - 1]!.source[1], unit.source[0]);
    const starting = [...reopen, ...active.filter(pair => pair.start === index || index === start && pair.start < start)];
    text += starting.map(open).join('') + stripMarkup(row, unit.source[0], unit.source[1]);
    stack.push(...starting);
    const ends = (pair: E2ELiteralPair) => pair.end === index + 1 || index === end - 1;
    const cut = stack.findIndex(ends);
    reopen = [];
    if (cut >= 0) {
      const closing = stack.slice(cut);
      text += [...closing].reverse().map(close).join('');
      reopen = closing.filter(pair => !ends(pair));
      stack = stack.slice(0, cut);
    }
  }
  return text;
}
