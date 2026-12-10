import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { constrainedLabels, e2eAccepts, e2eGrammatical, e2eLintClasses, pathFromLabels } from '../src/e2e-decoder';
import { e2eGroupUnits, e2eRenderSkazUnits, e2eRenderTagged, e2eSpansFromProbs, e2eUnitTexts, type E2EAngleSpan } from '../src/e2e-text';
import { createE2ETagConfig, decodeE2ETagChunk, decodeE2ETagProbabilities, type E2ETagResult, type E2ETagSidecar } from '../src/e2e-tag';
import type { E2ETextResources } from '../src/e2e-numerals';
import type { MorphologyResult } from '../src/morphology-analyzer';
import { localFixtureTests } from './local-fixture-tests';

// Expected values: babel_experiment/scripts/make_e2e_tag_fixtures.py (Python e2e_tag_reference on real ORT fp16 outputs
// of the exported v1 checkpoint graph and on cached validation log-probs). Morphology answers are the frozen Python
// ru_numerals ones for every word the SKAZ renderer looks up.
const root = resolve(import.meta.dirname, 'fixtures/e2e');
const json = <T>(name: string): T => JSON.parse(readFileSync(resolve(root, name), 'utf8')) as T;
function binary(name: string): ArrayBuffer {
  const bytes = readFileSync(resolve(root, name));
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

interface Expected {
  labels: number[]; ids: number[]; runs: Array<[number, number]>; units: string[]; probs: number[][];
  spans: E2EAngleSpan[]; text: string;
}
interface CorpusCases {
  classes: string[];
  clips: Array<{ clipId: string; frames: number; logProbs: number; angleLogits: number; expected: Expected }>;
  cacheClips: Array<{ clipId: string; kind: 'spans' | 'skaz'; frames: number; logProbs: number; frameProbs: number; expected: Expected }>;
  synthetic: Array<{ frames: number; scores: number; bias: boolean; labels: number[] }>;
  grouping: Array<{ clipId: string; ids: number[]; ranges: Array<[number, number]>; units: string[]; rendered: string[] }>;
  render: Array<{ units: string[]; spans: E2EAngleSpan[]; text: string }>;
}
const config = createE2ETagConfig(json<E2ETagSidecar>('e2e-tag.json'));
const corpusTest = localFixtureTests([resolve(root, 'cases.json')], () => {
  const cases = json<CorpusCases>('cases.json');
  const scores = new Uint16Array(binary('scores.f16'));
  const frameProbs = new Float32Array(binary('probs.f32'));
  const textResources = json<Omit<E2ETextResources, 'morphology'> & { morphology: Record<string, MorphologyResult> }>('text-resources.json');
  const resources: E2ETextResources = {
    ...textResources,
    morphology: {
      lookup(word) {
        const answer = textResources.morphology[word];
        if (!answer) throw new Error(`Fixture lacks the Python morphology answer for ${JSON.stringify(word)}`);
        return answer;
      },
    },
  };
  return { cases, scores, frameProbs, resources };
});
const V = config.vocabularySize, K = config.angleClasses.length;

function assertMatches(result: E2ETagResult, expected: Expected, label: string): void {
  assert.deepEqual(Array.from(result.labels), expected.labels, label);
  assert.deepEqual(result.tokens.map(token => token.id), expected.ids, label);
  assert.deepEqual(result.tokens.map(token => [token.startFrame, token.endFrame - 1]), expected.runs, label);
  assert.deepEqual(result.units.map(unit => unit.text), expected.units, label);
  assert.deepEqual(result.units.map(unit => unit.angleProbs), expected.probs.map(row => row.map(Math.fround)), label);
  assert.deepEqual(result.spans, expected.spans, label);
  assert.equal(result.text, expected.text, label);
}

corpusTest('ORT clips: labels, path, units, unit probabilities, spans and final text equal the Python reference', ({ cases, scores, resources }) => {
  assert.ok(cases.clips.length >= 20);
  for (const clip of cases.clips) {
    const logProbs = scores.subarray(clip.logProbs, clip.logProbs + clip.frames * V);
    const angle = scores.subarray(clip.angleLogits, clip.angleLogits + clip.frames * K);
    assertMatches(decodeE2ETagChunk(logProbs, angle, clip.frames, config, resources), clip.expected, clip.clipId);
  }
});

corpusTest('cached validation clips with angle spans and SKAZ equal the Python reference', ({ cases, scores, frameProbs, resources }) => {
  assert.ok(cases.cacheClips.some(clip => clip.kind === 'spans') && cases.cacheClips.some(clip => clip.kind === 'skaz'));
  for (const clip of cases.cacheClips) {
    const logProbs = scores.subarray(clip.logProbs, clip.logProbs + clip.frames * V);
    const probs = frameProbs.subarray(clip.frameProbs, clip.frameProbs + clip.frames * K);
    const result = decodeE2ETagProbabilities(logProbs, probs, clip.frames, config, resources);
    assertMatches(result, clip.expected, clip.clipId);
    assert.ok(clip.kind === 'spans' ? result.spans.length > 0 : result.text.includes('{СКАЗ:'), clip.clipId);
  }
});

corpusTest('synthetic annotation-heavy scores: constrained labels equal the Python reference (with and without bias)', ({ cases, scores }) => {
  for (const [index, item] of cases.synthetic.entries()) {
    const labels = constrainedLabels(scores.subarray(item.scores, item.scores + item.frames * V), item.frames, config.grammar,
      item.bias ? config.bias : undefined);
    assert.deepEqual(Array.from(labels), item.labels, `synthetic ${index}`);
  }
});

corpusTest('corpus token grouping and SKAZ written forms equal E2ETokenizer.group_units + e2e_skaz.render_units', ({ cases, resources }) => {
  for (const item of cases.grouping) {
    const ranges = e2eGroupUnits(config.tokenizer, item.ids);
    assert.deepEqual(ranges, item.ranges, item.clipId);
    const units = e2eUnitTexts(config.tokenizer, item.ids, ranges);
    assert.deepEqual(units, item.units, item.clipId);
    assert.deepEqual(e2eRenderSkazUnits(units, resources), item.rendered, item.clipId);
  }
});

corpusTest('angle span rendering equals e2e_tag_text.render (nesting, crossing, attributes)', ({ cases }) => {
  for (const item of cases.render) {
    assert.equal(e2eRenderTagged(item.units, item.spans, cases.classes, config.angleRenderAttributes), item.text, JSON.stringify(item));
  }
});

test('CTC collapse keeps repeats separated by blank and merges adjacent repeats', () => {
  const blank = config.blankId;
  assert.deepEqual(pathFromLabels([blank, 5, 5, blank, 5, 7, 7, blank], blank), { ids: [5, 5, 7], runs: [[1, 2], [4, 4], [5, 6]] });
  assert.deepEqual(Array.from(constrainedLabels(new Float32Array(0), 0, config.grammar)), []);
});

test('legacy vocabulary keeps the 3-state annotation grammar; a whole row accepts exactly what a chunk accepts', () => {
  assert.equal(config.grammar.states, 3);
  assert.deepEqual(Array.from(config.grammar.accept), [1, 0, 0]);
  assert.deepEqual(Array.from(config.grammar.acceptTerminal), [1, 0, 0]);
});

// Vocabulary v2 (atomic `--`/`...`, quote class): babel_experiment/scripts/make_e2e_polish_fixtures.py (Python
// e2e_constrained / e2e_tag_text.render on corpus-v3 validation targets, mutations and seeded score matrices).
interface PolishCases {
  sidecar: E2ETagSidecar;
  grammar: { states: number; lintClasses: number[]; nextSha256: string; nextSample: Array<[number, number, number]>;
    accept: number[]; acceptTerminal: number[] };
  sequences: Array<{ kind: string; ids: number[]; accept: boolean; acceptTerminal: boolean }>;
  spans: { thresholds: Record<string, number>; cases: Array<{ units: number; probs: number[]; spans: E2EAngleSpan[] }> };
  render: Array<{ units: string[]; spans: E2EAngleSpan[]; text: string }>;
  constrained: Array<{ frames: number; scores: number; labels: number[]; labelsTerminal: number[] }>;
}
const polishTest = localFixtureTests(['polish-v2.json', 'polish-v2.f16'].map(name => resolve(root, name)), () => {
  const polish = json<PolishCases>('polish-v2.json');
  return { polish, polishScores: new Uint16Array(binary('polish-v2.f16')), polishConfig: createE2ETagConfig(polish.sidecar) };
});

polishTest('v2 lint classes and product grammar tables equal e2e_constrained.Grammar.for_tokenizer', ({ polish, polishConfig }) => {
  const grammar = polishConfig.grammar;
  assert.deepEqual(Array.from(e2eLintClasses(polishConfig.tokenizer)), polish.grammar.lintClasses);
  assert.equal(grammar.states, polish.grammar.states);
  assert.ok(grammar.states > 3, 'v2 vocabulary enables the lint automaton');
  const next = Int32Array.from(grammar.next);
  assert.equal(createHash('sha256').update(new Uint8Array(next.buffer)).digest('hex'), polish.grammar.nextSha256);
  for (const [state, token, target] of polish.grammar.nextSample) assert.equal(grammar.next[state * grammar.vocabularySize + token], target);
  assert.deepEqual(Array.from(grammar.accept), polish.grammar.accept);
  assert.deepEqual(Array.from(grammar.acceptTerminal), polish.grammar.acceptTerminal);
});

polishTest('v2 accept verdicts (chunk and whole row) equal e2e_constrained.accepts on corpus targets and lint mutations', ({ polish, polishConfig }) => {
  assert.ok(polish.sequences.filter(item => item.kind === 'reference').length >= 300);
  for (const kind of ['double-punctuation', 'dash-dash-after-space', 'soft-sign-pair', 'lowercase-after-period', 'no-terminal-punctuation']) {
    assert.ok(polish.sequences.some(item => item.kind === kind), kind);
  }
  const grammar = polishConfig.grammar, blank = polishConfig.blankId;
  for (const item of polish.sequences) {
    assert.equal(e2eAccepts(item.ids, grammar), item.accept, `${item.kind} ${item.ids.join(',')}`);
    assert.equal(e2eAccepts(item.ids, grammar, true), item.acceptTerminal, `${item.kind} ${item.ids.join(',')} terminal`);
    const labels = item.ids.flatMap(id => [id, blank]);
    assert.equal(e2eGrammatical(labels, grammar, true), item.acceptTerminal, `${item.kind} labels`);
  }
});

polishTest('v2 seeded scores: constrained labels (chunk and whole row) equal e2e_constrained.constrained_labels', ({ polish, polishScores, polishConfig }) => {
  const V2 = polishConfig.vocabularySize;
  for (const [index, item] of polish.constrained.entries()) {
    const values = polishScores.subarray(item.scores, item.scores + item.frames * V2);
    assert.deepEqual(Array.from(constrainedLabels(values, item.frames, polishConfig.grammar)), item.labels, `case ${index}`);
    assert.deepEqual(Array.from(constrainedLabels(values, item.frames, polishConfig.grammar, undefined, true)), item.labelsTerminal,
      `case ${index} terminal`);
  }
});

polishTest('v2 quote spans render as ASCII quotes inside angle tags, equal to e2e_tag_text.render', ({ polish, polishConfig }) => {
  assert.ok(polish.render.some(item => item.spans.some(span => span.tag === 'цитата')));
  for (const item of polish.render) {
    assert.equal(e2eRenderTagged(item.units, item.spans, polishConfig.angleClasses, polishConfig.angleRenderAttributes), item.text,
      JSON.stringify(item));
  }
});

polishTest('v2 unit probabilities -> spans equal evaluate_e2e_tag.spans_from_probs (quote_membership for the quote class)', ({ polish, polishConfig }) => {
  const { thresholds, cases: spanCases } = polish.spans;
  assert.ok(spanCases.some(item => item.spans.some(span => span.tag === 'цитата')));
  for (const [index, item] of spanCases.entries()) {
    const spans = e2eSpansFromProbs(Float32Array.from(item.probs), item.units, polishConfig.angleClasses, thresholds);
    assert.deepEqual(spans, item.spans, `case ${index}`);
  }
});
