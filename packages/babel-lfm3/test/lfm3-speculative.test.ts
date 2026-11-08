import test from 'node:test';
import assert from 'node:assert/strict';
import { LFM3_MERGES_PATH, Lfm3BpeEncoder, Lfm3CtcDrafter } from '@nominy/babel-lfm3/draft';
import { lfm3Speculate, parseLfm3TextDecoderDeclaration, type Lfm3Speculation } from '@nominy/babel-lfm3/helpers';

const STOP = 7, JUNK = 999, PROMPT = 5;

/** A deterministic decoder: after a history whose generated part is a prefix of `target`, it predicts the next target
 * token (STOP at the end); after any other history it predicts JUNK. Its committed cache is the fed token history. */
function fakeDecoder(target: readonly number[]) {
  const committed: number[] = [];
  let maxFed = 0;
  const predict = (generated: readonly number[]) =>
    generated.every((token, i) => token === target[i]) ? (generated.length < target.length ? target[generated.length]! : STOP) : JUNK;
  const run = async (tokens: readonly number[], position: number, keep: number) => {
    assert.equal(position, PROMPT + committed.length, 'runs start at the committed cache');
    maxFed = Math.max(maxFed, tokens.length);
    const history = [...committed, ...tokens];
    const selected = Array.from({ length: keep }, (_, i) => predict(history.slice(0, history.length - keep + i + 1)));
    return { selected, commit: () => { committed.push(...tokens); }, discard: () => {} };
  };
  return { run, committed, maxFed: () => maxFed };
}

async function decode(target: readonly number[], draft: Lfm3Speculation['draft'], maxNewTokens = 100, maxRunTokens = 8, maxDraftTokens = 6) {
  const model = fakeDecoder(target);
  const ids = [target[0]!];
  let stopped = false;
  const emit = (token: number) => {
    if (token === STOP) { stopped = true; return false; }
    ids.push(token);
    return ids.length < maxNewTokens;
  };
  const counts = await lfm3Speculate(ids, PROMPT, maxNewTokens, { draft, maxDraftTokens, maxRunTokens }, () => ids.join(','), emit, model.run);
  // Every committed token is a token greedy decoding produced, in order.
  assert.deepEqual(model.committed, ids.slice(0, model.committed.length));
  return { ids, stopped, counts, maxFed: model.maxFed() };
}

test('speculative decoding keeps exactly the greedy tokens under any drafts', async () => {
  const target = Array.from({ length: 40 }, (_, i) => 10 + (i * 7) % 23);
  let seed = 1;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const drafts: Record<string, Lfm3Speculation['draft']> = {
    perfect: (text, max) => target.slice(text.split(',').length, text.split(',').length + max),
    wrong: (_, max) => Array.from({ length: max }, () => 500),
    empty: () => [],
    noisy: (text, max) => target.slice(text.split(',').length, text.split(',').length + max).map(token => random() < 0.2 ? 501 : token),
    overlong: (text) => target.slice(text.split(',').length)
  };
  for (const [name, draft] of Object.entries(drafts)) {
    const { ids, stopped } = await decode(target, draft);
    assert.deepEqual(ids, target, name);
    assert.equal(stopped, true, name);
  }
  const perfect = await decode(target, drafts.perfect!);
  assert.ok(perfect.counts.runs < target.length / 3, `perfect drafts need few runs (${perfect.counts.runs})`);
  assert.equal(perfect.counts.accepted, perfect.counts.drafted);
});

test('speculative decoding honours the length cap and never feeds more than maxRunTokens per run', async () => {
  const target = Array.from({ length: 40 }, (_, i) => 10 + i);
  const perfect: Lfm3Speculation['draft'] = (text, max) => target.slice(text.split(',').length, text.split(',').length + max);
  const capped = await decode(target, perfect, 12);
  assert.deepEqual(capped.ids, target.slice(0, 12));
  assert.equal(capped.stopped, false);
  // Drafts that are right except for their last token are always partially rejected, so accepted tokens pile up as
  // pending; the run size still never exceeds the cap (drafts shrink, then a draft-less run commits).
  const lastWrong: Lfm3Speculation['draft'] = (text, max) => [...target.slice(text.split(',').length, text.split(',').length + max - 1), 502];
  for (const maxRunTokens of [2, 3, 5]) {
    const piled = await decode(target, lastWrong, 100, maxRunTokens, 6);
    assert.deepEqual(piled.ids, target);
    assert.ok(piled.maxFed <= maxRunTokens, `fed ${piled.maxFed} with cap ${maxRunTokens}`);
  }
});

/** lfm3-vocab.bin layout: u32 count, u32 offsets[count + 1], token bytes. */
function vocabBin(tokens: readonly string[]): ArrayBuffer {
  const bytes = tokens.map(token => new TextEncoder().encode(token));
  const total = bytes.reduce((sum, b) => sum + b.length, 0), out = new Uint8Array(4 + (tokens.length + 1) * 4 + total);
  const view = new DataView(out.buffer);
  view.setUint32(0, tokens.length, true);
  let offset = 0;
  bytes.forEach((b, i) => { view.setUint32(4 + i * 4, offset, true); out.set(b, 4 + (tokens.length + 1) * 4 + offset); offset += b.length; });
  view.setUint32(4 + tokens.length * 4, offset, true);
  return out.buffer;
}
function mergesBin(merges: readonly [number, number, number][]): ArrayBuffer {
  const view = new DataView(new ArrayBuffer(4 + merges.length * 12));
  view.setUint32(0, merges.length, true);
  merges.forEach((merge, i) => merge.forEach((id, j) => view.setUint32(4 + i * 12 + j * 4, id, true)));
  return view.buffer;
}

test('BPE encoder: merge ranks, whole-token pre-tokens and pre-token splits', () => {
  //            0    1    2    3    4     5     6      7     8
  const vocab = ['a', 'b', 'c', ' ', 'ab', 'bc', 'abc', ' a', ','];
  const encoder = (merges: [number, number, number][]) => new Lfm3BpeEncoder(vocabBin(vocab), mergesBin(merges));
  // Lower rank wins: (b, c) before (a, b).
  assert.deepEqual(encoder([[1, 2, 5], [0, 1, 4]]).encode('cabc'), [2, 0, 5]);
  assert.deepEqual(encoder([[0, 1, 4], [1, 2, 5]]).encode('cabc'), [2, 4, 2]);
  // A pre-token that is a vocab entry stays whole even without merges reaching it; punctuation and spaced words split
  // (" abc" is not a vocab entry: bytes, then the (' ', 'a') merge).
  assert.deepEqual(encoder([[3, 0, 7]]).encode('abc, abc'), [6, 8, 7, 1, 2]);
  assert.deepEqual(encoder([]).encode('abc, abc'), [6, 8, 3, 0, 1, 2]);
  assert.throws(() => new Lfm3BpeEncoder(vocabBin(vocab), mergesBin([[0, 1, 40]])), /unknown tokens/);
});

test('CTC drafter: sentence case, partial words, punctuation and tags', () => {
  const encoder = new Lfm3BpeEncoder(vocabBin(['a']), mergesBin([]));
  const drafter = new Lfm3CtcDrafter('[смех] да, конечно. {СКАЗ: ну} вот*', encoder);
  assert.equal(drafter.draftText('', 10), 'Да, конечно. Ну вот');
  assert.equal(drafter.draftText('Да, кон', 10), 'ечно. Ну вот');
  assert.equal(drafter.draftText('Да', 10), ', конечно. Ну вот');
  assert.equal(drafter.draftText('Да, конечно.', 10), ' Ну вот');
  assert.equal(drafter.draftText('Да, конечно. Ну', 1), ' вот');
  assert.equal(drafter.draftText('Да, конечно. Ну вот', 10), '');
});

test('text decoder declarations: speculative settings are bundled and bounded', () => {
  const llm = { precision: 'q8f16', textAssets: 'lfm3/lfm3-text.json', vocab: 'lfm3/lfm3-vocab.bin', graph: 'lfm3/decoder_q8f16.onnx',
    requiredBufferBytes: 1, externalData: [{ path: 'decoder_q8f16.onnx_data', file: 'lfm3/decoder_q8f16.onnx_data' }],
    staticKv: { maxPositions: 4096, localWindow: 256 } };
  const files = new Set([llm.textAssets, llm.vocab, llm.graph, llm.externalData[0]!.file, LFM3_MERGES_PATH]);
  const parse = (speculative: unknown, bundle = files) =>
    parseLfm3TextDecoderDeclaration({ schema: 'babel-lfm3-text-decoder-v1', default: 'llm', llm: { ...llm, speculative } }, bundle);
  const valid = { merges: LFM3_MERGES_PATH, maxDraftTokens: 16, maxRunTokens: 3 };
  assert.deepEqual(parse(valid).speculative, valid);
  assert.equal(parse(undefined).speculative, undefined);
  assert.throws(() => parse(valid, new Set([...files].filter(file => file !== LFM3_MERGES_PATH))));
  for (const bad of [{ maxDraftTokens: 0 }, { maxDraftTokens: 65 }, { maxRunTokens: 1 }, { maxRunTokens: 66 }, { maxRunTokens: 2.5 },
    { merges: 'lfm3/other.bin' }]) {
    assert.throws(() => parse({ ...valid, ...bad }), JSON.stringify(bad));
  }
});
