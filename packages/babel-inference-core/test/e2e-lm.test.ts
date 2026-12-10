import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { alignE2EIds, decodeE2ELm, normalizeE2ELmWord, parseE2ELanguageModel, searchE2ELm } from '../src/e2e-lm';
import { biasedScores, e2eGrammar, e2eGrammatical, pathFromLabels } from '../src/e2e-decoder';
import { e2eTokenizer } from '../src/e2e-text';
import { createE2ETagConfig, type E2ETagSidecar } from '../src/e2e-tag';
import { localFixtureTests } from './local-fixture-tests';

const fixture = JSON.parse(readFileSync(new URL('./fixtures/e2e/lm-mini.json', import.meta.url), 'utf8'));
const lm = parseE2ELanguageModel(fixture.model);
const pieces = [' ', ' кот', ' кит', ' спит', ' плывет'];
const special = ['{СКАЗ:', '{ИСКАЖ:', '}', '[смех]'];
const tokenizer = e2eTokenizer({ pieces, pieceIsWordStart: pieces.map(() => true), specialTokens: special,
  squareTokens: ['[смех]'], curlyOpeners: ['{СКАЗ:', '{ИСКАЖ:'], curlyClose: '}', spaceId: 0 });
const V = 10, BLANK = 9;
const grammar = e2eGrammar({ vocabularySize: V, blank: BLANK, openId: 5, closeId: 7,
  specialIds: [5, 6, 7, 8], forbiddenIds: [6] });
const params = { semiring: 'max' as const, beam: 8, topk: 6, prune: 8, alpha: .1, beta: .5 };

test('exported count reader matches Python on seen, backed-off and unknown histories', () => {
  for (const query of fixture.queries) {
    const [u, v, w] = query.words.map((word: string) => lm.wordId(word));
    assert.ok(Math.abs(lm.logp(u, v, w) - query.logp) < 1e-14, query.words.join(' '));
  }
  const ids = fixture.model.unigram.word as number[];
  const sum = ids.reduce((p, w) => p + Math.exp(lm.logp(lm.start, lm.start, w)), Math.exp(lm.logp(lm.start, lm.start, -1)));
  assert.ok(Math.abs(sum - 1) < 1e-14, 'conditional probability includes one unknown-word class');
});

test('LM resolves an acoustic near-tie using word context, without rewriting an emitted word', () => {
  const scores = new Float32Array(3 * V).fill(-20);
  scores[1] = -.15; scores[2] = -.1;
  scores[V + BLANK] = 0;
  scores[2 * V + 3] = -.1;
  assert.deepEqual(searchE2ELm(scores, 3, tokenizer, grammar, lm, { ...params, alpha: 0, beta: 0 }), [2, 3]);
  assert.deepEqual(searchE2ELm(scores, 3, tokenizer, grammar, lm, params), [1, 3]);
});

test('forced CTC alignment keeps the blank separating repeated tokens and terminal tie priority', () => {
  const scores = new Float32Array(4 * V).fill(-10), wanted = [1, BLANK, 1, 3];
  wanted.forEach((id, t) => { scores[t * V + id] = 0; });
  const labels = alignE2EIds(scores, 4, V, BLANK, [1, 1, 3]);
  assert.deepEqual(Array.from(labels), wanted);
  assert.deepEqual(pathFromLabels(labels, BLANK).ids, [1, 1, 3]);
  assert.deepEqual(Array.from(alignE2EIds(new Float32Array(3 * V), 3, V, BLANK, [1])), [1, 1, 1]);
  assert.throws(() => alignE2EIds(scores.subarray(0, 2 * V), 2, V, BLANK, [1, 1]), /no finite CTC alignment/);
});

test('a beam ending inside a group uses the documented complete-path decoder and records that fact', () => {
  const scores = new Float32Array(2 * V).fill(-20);
  scores[5] = 0; scores[BLANK] = -5;
  scores[V + 1] = 0; scores[V + BLANK] = -5;
  const search = { ...params, beam: 1, topk: 2, alpha: 0, beta: 0 };
  assert.equal(searchE2ELm(scores, 2, tokenizer, grammar, lm, search), null);
  const decoded = decodeE2ELm(scores, 2, tokenizer, grammar, new Float32Array(V), lm, search);
  assert.equal(decoded.fallback, true);
  assert.equal(e2eGrammatical(decoded.labels, grammar), true);
  assert.deepEqual(pathFromLabels(decoded.labels, BLANK).ids, [1]);
});

test('LM normalization preserves the reference casefold projection rather than silently losing letters', () => {
  assert.equal(normalizeE2ELmWord('--Ёж-ẞ-ﬃ-ᲀ--'), 'еж-ss-ffi-в');
  assert.equal(normalizeE2ELmWord('İ-ſ-ǰ-ẖ-ŉ'), 'i-s-j-h-n');
  assert.equal(normalizeE2ELmWord('{СКАЗ:'), 'сказ');
  assert.equal(normalizeE2ELmWord('...'), '');
});

/** Frozen pre-checkpoint recurrence; deliberately retains the dense trace as an independent oracle. */
function denseAlignmentReference(scores: Float32Array, frames: number, size: number, blank: number, ids: readonly number[]): Int32Array {
  const labels = new Int32Array(frames).fill(blank);
  if (!ids.length) return labels;
  const width = 2 * ids.length + 1, symbols = new Int32Array(width).fill(blank);
  ids.forEach((id, index) => { symbols[2 * index + 1] = id; });
  const back = new Uint8Array(frames * width);
  let previous = new Float32Array(width).fill(-Infinity), current = new Float32Array(width);
  previous[0] = scores[blank]!; previous[1] = scores[ids[0]!]!;
  for (let t = 1; t < frames; t++) {
    for (let s = 0; s < width; s++) {
      let value = previous[s]!, advance = 0;
      if (s > 0 && previous[s - 1]! > value) { value = previous[s - 1]!; advance = 1; }
      if (s >= 3 && (s & 1) && symbols[s] !== symbols[s - 2] && previous[s - 2]! > value) {
        value = previous[s - 2]!; advance = 2;
      }
      current[s] = Math.fround(value + scores[t * size + symbols[s]!]!);
      back[t * width + s] = advance;
    }
    const swap = previous; previous = current; current = swap;
  }
  let state = previous[width - 1]! > previous[width - 2]! ? width - 1 : width - 2;
  if (!Number.isFinite(previous[state]!)) throw new Error('Beam hypothesis has no finite CTC alignment');
  for (let t = frames - 1; t >= 0; t--) {
    if (state & 1) labels[t] = ids[(state - 1) / 2]!;
    state -= back[t * width + state]!;
  }
  return labels;
}

test('checkpointed alignment equals the old dense labels on repeated ids, exact ties and partial/exact replay blocks', () => {
  for (const frames of [1153, 1297]) for (const mode of ['ties', 'quantized', 'rounding'] as const) {
    const ids = Array.from({ length: 500 }, (_, index) => mode === 'ties' ? 1 : 1 + Math.floor(index / 3) % 3);
    assert.ok(frames * (2 * ids.length + 1) > 1024 * 1024, 'exercise checkpoint storage, not the ordinary dense path');
    let random = 0x13579bdf;
    const scores = Float32Array.from({ length: frames * V }, () => {
      random = (Math.imul(random, 1664525) + 1013904223) >>> 0;
      return mode === 'ties' ? 0 : mode === 'quantized' ? -(random % 8) / 8 : -0.1 + (random % 31) * 1e-7;
    });
    const before = scores.slice(), expected = denseAlignmentReference(scores, frames, V, BLANK, ids);
    const actual = alignE2EIds(scores, frames, V, BLANK, ids);
    assert.deepEqual(actual, expected, `${frames}/${mode}`);
    assert.deepEqual(scores, before, 'replay never mutates cached scores');
    assert.deepEqual(pathFromLabels(actual, BLANK).ids, ids);
    if (mode === 'ties') assert.equal(actual[frames - 1], ids.at(-1), 'terminal ties still choose token, not blank');
  }
});

test('checkpointed alignment preserves rejection of impossible repeated-token hypotheses', () => {
  const frames = 1001, ids = new Array<number>(700).fill(1), scores = new Float32Array(frames * V);
  assert.ok(frames * (2 * ids.length + 1) > 1024 * 1024);
  assert.throws(() => denseAlignmentReference(scores, frames, V, BLANK, ids), /no finite CTC alignment/);
  assert.throws(() => alignE2EIds(scores, frames, V, BLANK, ids), /no finite CTC alignment/);
});

// Vocabulary v2: babel_experiment/scripts/make_e2e_polish_fixtures.py (e2e_lm_decode.Searcher.search, max semiring,
// with the lint grammar, the terminal accept set and the normalized-stutter constraint; tiny LM from corpus-v3 train).
interface PolishCases {
  sidecar: E2ETagSidecar; lm: unknown; searchParams: { semiring: 'max'; beam: number; topk: number; prune: number; alpha: number; beta: number };
  normalize: Array<[string, string]>;
  search: Array<{ kind: string; units: string[]; frames: number; scores: number; target: number[]; ids: number[] | null;
    idsTerminal: number[] | null; decode: { ids: number[]; fallback: boolean }; decodeTerminal: { ids: number[]; fallback: boolean } }>;
}
const polishPath = fileURLToPath(new URL('./fixtures/e2e/polish-v2.json', import.meta.url));
const scoresPath = fileURLToPath(new URL('./fixtures/e2e/polish-v2.f16', import.meta.url));
const polishTest = localFixtureTests([polishPath, scoresPath], () => {
  const polish = JSON.parse(readFileSync(polishPath, 'utf8')) as PolishCases;
  const bytes = readFileSync(scoresPath);
  const polishScores = new Uint16Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  return { polish, polishScores, polishConfig: createE2ETagConfig(polish.sidecar), polishLm: parseE2ELanguageModel(polish.lm) };
});

polishTest('LM normalization equals e2e_lm_decode.normalize on stutter fragments and punctuation', ({ polish }) => {
  for (const [word, expected] of polish.normalize) assert.equal(normalizeE2ELmWord(word), expected, word);
});

polishTest('v2 LM search (chunk and whole row, stutter and doubled-letter checks) equals e2e_lm_decode.Searcher.search', ({ polish, polishScores, polishConfig, polishLm }) => {
  const { tokenizer, grammar, vocabularySize: size } = polishConfig;
  assert.ok(polish.search.some(item => item.idsTerminal === null), 'a whole row can lack an accepted prefix');
  const probe = (units: string) => polish.search.find(item => item.units.join(' ') === units)!;
  assert.deepEqual(probe('Я при- пришел.').ids, probe('Я при- пришел.').target, 'a fragment continued by its word is kept');
  assert.notDeepEqual(probe('Я при- ушел.').ids, probe('Я при- ушел.').target, 'a fragment not continued by its word is dropped');
  const doubled = polish.search.filter(item => item.kind === 'doubled' && item.units.join(' ') !== 'Да там.');
  assert.ok(doubled.length >= 3 && doubled.every(item => item.ids !== null && item.ids.join() !== item.target.join()),
    'an out-of-LM word that is an LM word with one doubled letter removed (ттам -> там) is rejected');
  assert.ok(polishLm.inVocabulary('там') && !polishLm.inVocabulary('ттам'));
  assert.deepEqual(probe('Да там.').ids, probe('Да там.').target, 'the LM word itself is kept');
  for (const item of polish.search) {
    const scores = biasedScores(polishScores.subarray(item.scores, item.scores + item.frames * size), item.frames, size);
    assert.deepEqual(searchE2ELm(scores, item.frames, tokenizer, grammar, polishLm, polish.searchParams), item.ids, `${item.kind} ${item.target}`);
    assert.deepEqual(searchE2ELm(scores, item.frames, tokenizer, grammar, polishLm, polish.searchParams, true), item.idsTerminal,
      `${item.kind} ${item.target} terminal`);
    for (const [terminal, expected] of [[false, item.decode], [true, item.decodeTerminal]] as const) {
      const decoded = decodeE2ELm(scores, item.frames, tokenizer, grammar, new Float32Array(size), polishLm, polish.searchParams, terminal);
      assert.deepEqual({ ids: pathFromLabels(decoded.labels, grammar.blank).ids, fallback: decoded.fallback }, expected,
        `${item.kind} ${item.target} decode terminal=${terminal}`);
    }
  }
});

polishTest('v2 whole-row decode: a failed row-end search retries the LM search without the row-end rule (e2e_lm_decode._decode)', ({ polish }) => {
  const retried = polish.search.filter(item => item.idsTerminal === null && item.ids !== null);
  assert.ok(retried.length > 0);
  for (const item of retried) assert.deepEqual(item.decodeTerminal, { ids: item.ids, fallback: false }, item.units.join(' '));
  const failed = polish.search.filter(item => item.idsTerminal === null && item.ids === null);
  for (const item of failed) assert.deepEqual(item.decodeTerminal, item.decode, 'the LM-free fallback uses the chunk accept set');
});
