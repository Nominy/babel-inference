import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gunzipSync } from 'node:zlib';
import {
  E2ETargetEncodingError, assertE2ETargetEncoderMatches, createE2ETargetEncoder, e2eCheckedEncode, type E2ETargets,
} from '../src/e2e-encode';
import { e2eLiteralRow, e2eLiteralTargetUnits, parseE2ELiteral, renderE2ELiteralUnits } from '../src/e2e-literal';
import { e2eTargetUnits, pySplit, type E2EAngleSpan } from '../src/e2e-text';
import type { E2ETextResources } from '../src/e2e-numerals';
import type { MorphologyResult } from '../src/morphology-analyzer';
import { localFixtureTests } from './local-fixture-tests';

// Expected values: babel_experiment/scripts/export_e2e_ctc_targets.py (`resource` -> ctc-targets.json, `golden` ->
// golden.json.gz) from the v3_e2e_ctc SentencePiece model, corpus-v2/v3 validation+test and the dev300 LLM hypotheses.
const root = resolve(import.meta.dirname, 'fixtures/e2e-encode');
const document = JSON.parse(readFileSync(resolve(root, 'ctc-targets.json'), 'utf8'));
const encoder = createE2ETargetEncoder(document);

interface Encoded { ids?: string; ends?: number[]; error?: string }
interface LiteralCase extends Encoded {
  source: string; clipId: string; text: string; units: string[]; spans: E2EAngleSpan[]; issues: Record<string, number>;
  glued?: number; targetUnits?: string[];
}
interface EncoderGolden {
  schema: string; idBase: number; source: { spModelSha256: string; vocabularySha256: string };
  textResources: Omit<E2ETextResources, 'morphology'> & { morphology: Record<string, MorphologyResult> };
  pythonWhitespace: number[];
  characters: Array<[string, number[], number[]]>;
  corpus: Array<{ clipId: string; units: string[] } & Encoded>;
  toTarget: Array<{ clipId: string; units: string[]; targetUnits: string[] }>;
  literal: LiteralCase[];
}
const goldenPath = resolve(root, 'golden.json.gz');
const goldenTest = localFixtureTests([goldenPath], () => {
  const golden = JSON.parse(gunzipSync(readFileSync(goldenPath)).toString('utf8')) as EncoderGolden;
  const resources: E2ETextResources = {
    ...golden.textResources,
    morphology: {
      lookup(word) {
        const answer = golden.textResources.morphology[word];
        if (!answer) throw new Error(`Fixture lacks the Python morphology answer for ${JSON.stringify(word)}`);
        return answer;
      },
    },
  };
  return { golden, resources };
});
const vocabulary = { squareTags: document.squareTags, squareCatchAll: document.squareCatchAll, angleClasses: document.angleClasses };

/** Python TokenizationError / literal-chain ValueError messages. */
const PYTHON_MESSAGES: Record<E2ETargetEncodingError['reason'], (unit: number | null) => string> = {
  'empty-unit': () => 'empty unit',
  'outside-alphabet': () => 'text contains characters outside the SentencePiece alphabet',
  'not-lossless': () => 'tokenization is not lossless',
  'unit-not-lossless': () => 'unit token range does not decode to the unit',
  'quote-only-unit': unit => `unit ${unit} consists of quotation marks only`,
};

function actual(idBase: number, run: () => E2ETargets): Encoded {
  try {
    const { ids, ranges } = run();
    ranges.forEach(([start], index) => assert.equal(start, index ? ranges[index - 1]![1] : 0));
    return { ids: String.fromCharCode(...ids.map(id => idBase + id)), ends: ranges.map(([, end]) => end) };
  } catch (error) {
    if (!(error instanceof E2ETargetEncodingError)) throw error;
    return { error: PYTHON_MESSAGES[error.reason](error.unit) };
  }
}

function expected(item: Encoded): Encoded {
  return item.error !== undefined ? { error: item.error } : { ids: item.ids, ends: item.ends };
}

/** Collected so a failure lists every mismatching case instead of the first. */
function assertNoFailures(failures: string[], total: number, label: string): void {
  assert.equal(failures.length, 0, `${label}: ${failures.length}/${total} mismatches\n${failures.slice(0, 20).join('\n')}`);
}

goldenTest('encoder data is bound to the golden tokenizer and the CTC head vocabulary', ({ golden }) => {
  assert.equal(golden.schema, 'babel-e2e-ctc-targets-golden-v1');
  assert.deepEqual(golden.source.spModelSha256, document.source.spModelSha256);
  assert.deepEqual(golden.source.vocabularySha256, document.source.vocabularySha256);
  const sidecar = JSON.parse(readFileSync(resolve(import.meta.dirname, 'fixtures/e2e/e2e-tag.json'), 'utf8'));
  // The fixture sidecar is the v1 vocabulary (no atomic `--`/`...`): pieces match, the special-token layout does not.
  assert.deepEqual(encoder.strings.slice(0, 256), sidecar.pieces);
  assert.throws(() => assertE2ETargetEncoderMatches(encoder, sidecar), /does not match/);
  assertE2ETargetEncoderMatches(encoder, { ...sidecar, specialTokens: document.specialTokens, blankId: document.blankId,
    numClasses: document.numClasses, angleClasses: document.angleClasses });
});

goldenTest('Python str.split() whitespace is exactly str.isspace()', ({ golden }) => {
  const space = new Set(golden.pythonWhitespace), failures: string[] = [];
  for (let cp = 0; cp < 0x110000; cp++) {
    if (cp >= 0xd800 && cp <= 0xdfff) continue;
    if ((pySplit(`a${String.fromCodePoint(cp)}b`).length === 2) !== space.has(cp)) failures.push(cp.toString(16));
  }
  assertNoFailures(failures, 0x110000, 'whitespace');
});

goldenTest('SentencePiece normalizer + unigram encode equal Python on every representable BMP character', ({ golden }) => {
  const failures: string[] = [];
  for (const [text, first, rest] of golden.characters) {
    const got = [encoder.sentencePiece(text), encoder.sentencePiece(text, true)];
    if (JSON.stringify(got) !== JSON.stringify([first, rest])) failures.push(`${JSON.stringify(text)}: ${JSON.stringify(got)} != ${JSON.stringify([first, rest])}`);
  }
  assertNoFailures(failures, golden.characters.length, 'characters');
  assert.ok(golden.characters.length > 500);
});

goldenTest('corpus-v3 validation+test targets encode exactly like E2ETokenizer.checked_encode', ({ golden }) => {
  const failures: string[] = [];
  for (const row of golden.corpus) {
    const got = actual(golden.idBase, () => e2eCheckedEncode(encoder, row.units));
    if (JSON.stringify(got) !== JSON.stringify(expected(row))) failures.push(`${row.clipId}: ${JSON.stringify(got).slice(0, 200)}`);
  }
  assertNoFailures(failures, golden.corpus.length, 'corpus');
  assert.equal(golden.corpus.length, 6697);
});

goldenTest('to_target (right to left) reproduces corpus-v2 target units', ({ golden, resources }) => {
  const failures = golden.toTarget.filter(row => JSON.stringify(e2eTargetUnits(row.units, resources)) !== JSON.stringify(row.targetUnits))
    .map(row => row.clipId);
  assertNoFailures(failures, golden.toTarget.length, 'toTarget');
  assert.ok(golden.toTarget.length > 300);
});

goldenTest('literal rows (dev300 LLM hypotheses, corpus references) parse, convert and encode exactly like Python', ({ golden, resources }) => {
  const failures: string[] = [];
  let dev300 = 0, encoded = 0;
  for (const item of golden.literal) {
    dev300 += Number(item.source === 'dev300-hypothesis');
    const parse = parseE2ELiteral(item.text, vocabulary);
    const label = `${item.source} ${item.clipId}`;
    if (JSON.stringify(parse.units.map(unit => unit.text)) !== JSON.stringify(item.units)) { failures.push(`${label}: units`); continue; }
    if (JSON.stringify(parse.spans) !== JSON.stringify(item.spans)) { failures.push(`${label}: spans`); continue; }
    if (JSON.stringify(Object.entries(parse.issues).sort()) !== JSON.stringify(Object.entries(item.issues).sort())) { failures.push(`${label}: issues`); continue; }
    let targets: string[] | undefined;
    const got = actual(golden.idBase, () => {
      targets = e2eLiteralTargetUnits(e2eLiteralRow(item.text, vocabulary), resources);
      return e2eCheckedEncode(encoder, targets);
    });
    // Python stops before target units on a glue/strip_quotes error; otherwise targetUnits is omitted when equal to units.
    if (targets && JSON.stringify(targets) !== JSON.stringify(item.targetUnits ?? item.units)) { failures.push(`${label}: target units`); continue; }
    if (JSON.stringify(got) !== JSON.stringify(expected(item))) { failures.push(`${label}: ${JSON.stringify(got).slice(0, 160)}`); continue; }
    encoded += Number(got.error === undefined);
  }
  assertNoFailures(failures, golden.literal.length, 'literal');
  assert.equal(dev300, 300);
  assert.equal(encoded, golden.literal.filter(item => item.error === undefined).length);
});

function assertBalanced(text: string, label: string): void {
  const stack: string[] = [];
  for (const match of text.matchAll(/<(\/?)([^<>\r\n/][^<>\r\n]*)>/gu)) {
    const name = match[2]!.split('=', 1)[0]!.trim().toLowerCase();
    if (!match[1]) stack.push(name);
    else assert.equal(stack.pop(), name, `${label}: unbalanced close in ${JSON.stringify(text)}`);
  }
  assert.equal(stack.length, 0, `${label}: unclosed tag in ${JSON.stringify(text)}`);
}

function withoutMarkup(text: string): string {
  return text.replace(/<\/?[^<>\r\n/][^<>\r\n]*>|\{\{[^{}]*\}\}/gu, '');
}

goldenTest('every LLM literal row round-trips: verbatim units, exact whole row, balanced cut intervals', ({ golden }) => {
  let rows = 0, intervals = 0;
  for (const item of golden.literal) {
    const row = e2eLiteralRow(item.text, vocabulary), label = `${item.source} ${item.clipId}`, n = row.units.length;
    rows++;
    // Units are verbatim, ordered, non-overlapping source slices; gaps hold only whitespace and markup.
    let cursor = 0;
    for (const unit of row.units) {
      assert.equal(unit.surface, item.text.slice(unit.source[0], unit.source[1]), label);
      assert.ok(unit.source[0] >= cursor && unit.source[1] > unit.source[0], label);
      cursor = unit.source[1];
    }
    assert.equal(renderE2ELiteralUnits(row, 0, n), item.text, label);
    const balancedSource = !item.issues.angle_unclosed && !item.issues.angle_unmatched_close && !item.issues.angle_crossing;
    const cuts: Array<[number, number]> = [];
    for (let k = 1; k < n; k++) cuts.push([0, k], [k, n]);
    for (let k = 0; k < n; k++) cuts.push([k, k + 1]);
    for (const [start, end] of cuts) {
      const text = renderE2ELiteralUnits(row, start, end);
      if (balancedSource) assertBalanced(text, label);
      const body = withoutMarkup(item.text.slice(row.units[start]!.source[0], row.units[end - 1]!.source[1]));
      assert.equal(withoutMarkup(text), body, `${label} [${start}, ${end})`);
      intervals++;
    }
    if (balancedSource && n > 1) {
      // Splitting a row anywhere and rejoining the halves keeps every word, in order, with the original spacing.
      for (let k = 1; k < n; k++) {
        const gap = withoutMarkup(item.text.slice(row.units[k - 1]!.source[1], row.units[k]!.source[0]));
        assert.equal(withoutMarkup(renderE2ELiteralUnits(row, 0, k) + gap + renderE2ELiteralUnits(row, k, n)),
          withoutMarkup(item.text.slice(row.units[0]!.source[0], row.units[n - 1]!.source[1])), label);
      }
    }
  }
  assert.equal(rows, golden.literal.length);
  assert.ok(intervals > rows);
});

test('a cut angle span is closed and reopened at the cut', () => {
  const row = e2eLiteralRow('О, <смех-в-речи>робот тут, смотри</смех-в-речи> [смех] <иностранная-речь="EN">moon rock</иностранная-речь> там.', vocabulary);
  assert.deepEqual(row.units.map(unit => unit.surface), ['О,', 'робот', 'тут,', 'смотри', '[смех]', 'moon', 'rock', 'там.']);
  assert.equal(renderE2ELiteralUnits(row, 0, 2), 'О, <смех-в-речи>робот</смех-в-речи>');
  assert.equal(renderE2ELiteralUnits(row, 2, 6), '<смех-в-речи>тут, смотри</смех-в-речи> [смех] <иностранная-речь="EN">moon</иностранная-речь>');
  assert.equal(renderE2ELiteralUnits(row, 6, 8), '<иностранная-речь="EN">rock</иностранная-речь> там.');
  assert.equal(renderE2ELiteralUnits(row, 0, 8), row.text);
  const crossing = e2eLiteralRow('<смех-в-речи>а <искаженная-речь>б</смех-в-речи> в</искаженная-речь> г', vocabulary);
  assert.equal(renderE2ELiteralUnits(crossing, 1, 3), '<смех-в-речи><искаженная-речь>б</искаженная-речь></смех-в-речи> <искаженная-речь>в</искаженная-речь>');
  assertBalanced(renderE2ELiteralUnits(crossing, 1, 3), 'crossing');
});

test('unrepresentable text is rejected with a typed error naming the unit', () => {
  assert.throws(() => e2eCheckedEncode(encoder, ['Робот,', 'луרגно']),
    (error: unknown) => error instanceof E2ETargetEncodingError && error.reason === 'outside-alphabet' && error.unit === 1);
  assert.throws(() => e2eCheckedEncode(encoder, ['  ']), (error: unknown) => error instanceof E2ETargetEncodingError && error.reason === 'empty-unit');
  const resources: E2ETextResources = { numeralValues: {}, casefold: {}, morphology: { lookup: () => { throw new Error('Unexpected morphology lookup'); } } };
  assert.throws(() => e2eLiteralTargetUnits(e2eLiteralRow('"', vocabulary), resources),
    (error: unknown) => error instanceof E2ETargetEncodingError && error.reason === 'quote-only-unit');
});
