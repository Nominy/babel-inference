import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { LFM3_LLM_ENCODER_PATCH_INDEX_PATH, LFM3_LLM_ENCODER_PATCH_PATH, LFM3_LLM_ENCODER_SIDECAR_PATH, Lfm3Detokenizer,
  applyLfm3GraphPatch, lfm3AudioTokenCount, lfm3CtcHintText, lfm3GreedyToken, lfm3MaxNewTokens, lfm3PrefillChunks, lfm3PromptIds,
  lfm3SuppressMask, parseLfm3GraphPatchIndex, parseLfm3TextAssets, parseLfm3TextDecoderDeclaration } from '@nominy/babel-lfm3/helpers';
import { LFM3_MERGES_PATH } from '@nominy/babel-lfm3/draft';

// lfm3-text.json as exported (babel_experiment/scripts/export_lfm3_text_assets.py); golden values produced from the
// HF processor/tokenizer by scripts/lfm3-parity/lfm3_parity_reference.py fixtures.
const rawAssets = JSON.parse(readFileSync(new URL('./fixtures/lfm3-text.json', import.meta.url), 'utf8')) as Record<string, unknown>;
const assets = parseLfm3TextAssets(rawAssets);
interface Golden {
  audioTokenCounts: { samples: number; tokens: number }[];
  prompts: { samples: number; ids: number[] }[];
  maxNewTokens: { durationSeconds: number; maxNewTokens: number }[];
  detokenizer: { pieces: Record<string, string>; cases: { name: string; ids: number[]; text: string }[] };
}
const goldenPath = new URL('./fixtures/lfm3-text-golden.json', import.meta.url);
const golden = existsSync(goldenPath) ? JSON.parse(readFileSync(goldenPath, 'utf8')) as Golden : undefined;
const skipGolden = { skip: !golden && 'Missing local-only fixture: lfm3-text-golden.json' };

/** A vocab.bin with the real byte strings of the golden ids and empty pieces elsewhere (same layout as lfm3-vocab.bin). */
function sparseVocab(count: number, pieces: Record<string, string>): Uint8Array {
  const bytes = Array.from({ length: count }, (_, id) => pieces[id] === undefined ? new Uint8Array() : Buffer.from(pieces[id], 'base64'));
  const blobLength = bytes.reduce((sum, piece) => sum + piece.length, 0);
  const out = new Uint8Array(4 * (count + 2) + blobLength), view = new DataView(out.buffer);
  view.setUint32(0, count, true);
  let offset = 0;
  bytes.forEach((piece, id) => {
    view.setUint32(4 + 4 * id, offset, true);
    out.set(piece, 4 * (count + 2) + offset);
    offset += piece.length;
  });
  view.setUint32(4 + 4 * count, offset, true);
  return out;
}

test('audio token count follows the HF processor', skipGolden, () => {
  assert.ok(golden!.audioTokenCounts.length >= 10);
  for (const { samples, tokens } of golden!.audioTokenCounts) assert.equal(lfm3AudioTokenCount(assets, samples), tokens, `${samples} samples`);
  // Spot values of the formula: 20 s -> 250; anything up to nFft + hop -> 1.
  assert.equal(lfm3AudioTokenCount(assets, 320000), 250);
  assert.equal(lfm3AudioTokenCount(assets, 1), 1);
  assert.equal(lfm3AudioTokenCount(assets, 400), 1);
  assert.equal(lfm3AudioTokenCount(assets, 401), 1);
  assert.throws(() => lfm3AudioTokenCount(assets, 0), RangeError);
  assert.throws(() => lfm3AudioTokenCount(assets, 1.5), RangeError);
});

test('prompt ids match the HF chat template', skipGolden, () => {
  for (const { samples, ids } of golden!.prompts) assert.deepEqual(lfm3PromptIds(assets, lfm3AudioTokenCount(assets, samples)), ids);
  const ids = lfm3PromptIds(assets, 3);
  assert.equal(ids.filter(id => id === assets.prompt.audioToken).length, 3);
  assert.equal(ids.length, assets.prompt.prefix.length + 3 + assets.prompt.suffix.length);
  assert.throws(() => lfm3PromptIds(assets, 0), RangeError);
});

test('max new tokens is int(16 + 12 s) like the PyTorch reference', skipGolden, () => {
  for (const { durationSeconds, maxNewTokens } of golden!.maxNewTokens) assert.equal(lfm3MaxNewTokens(assets, durationSeconds), maxNewTokens);
  assert.throws(() => lfm3MaxNewTokens(assets, Number.NaN), RangeError);
});

test('detokenizer reproduces HF skip-special decoding', skipGolden, () => {
  const goldenDetokenizer = golden!.detokenizer;
  const detokenizer = new Lfm3Detokenizer(sparseVocab(assets.vocab.count, goldenDetokenizer.pieces));
  assert.equal(detokenizer.count, assets.vocab.count);
  const names = goldenDetokenizer.cases.map(item => item.name);
  for (const required of ['russian', 'markup', 'emoji-newline', 'special-skipped', 'truncated-utf8']) assert.ok(names.includes(required), required);
  for (const { name, ids, text } of goldenDetokenizer.cases) assert.equal(detokenizer.decode(ids), text, name);
  for (const id of assets.stopIds) assert.equal(detokenizer.tokenBytes(id).length, 0);
  assert.equal(detokenizer.decode([assets.vocab.count, 127999]), '');
});

test('detokenizer rejects malformed vocab files', () => {
  const vocab = sparseVocab(4, { 1: Buffer.from('ab').toString('base64') });
  assert.equal(new Lfm3Detokenizer(vocab).decode([1, 1, 0, 3]), 'abab');
  assert.throws(() => new Lfm3Detokenizer(vocab.subarray(0, vocab.length - 1)));
  assert.throws(() => new Lfm3Detokenizer(new Uint8Array(4)));
});

test('prefill chunks cap tokens and hand each chunk its own audio rows in order', () => {
  const ids = lfm3PromptIds(assets, 1100);
  const chunks = lfm3PrefillChunks(ids, assets.prompt.audioToken);
  assert.deepEqual(chunks.map(chunk => [chunk.start, chunk.end]), [[0, 1024], [1024, ids.length]]);
  assert.deepEqual(chunks.map(chunk => [chunk.audioStart, chunk.audioEnd]),
    [[0, 1024 - assets.prompt.prefix.length], [1024 - assets.prompt.prefix.length, 1100]]);
  for (const chunk of chunks) {
    assert.equal(ids.slice(chunk.start, chunk.end).filter(id => id === assets.prompt.audioToken).length, chunk.audioEnd - chunk.audioStart);
  }
  assert.deepEqual(lfm3PrefillChunks(lfm3PromptIds(assets, 250), assets.prompt.audioToken),
    [{ start: 0, end: assets.prompt.prefix.length + 250 + assets.prompt.suffix.length, audioStart: 0, audioEnd: 250 }]);
  assert.deepEqual(lfm3PrefillChunks([5, 9, 9, 5, 9], 9, 2), [
    { start: 0, end: 2, audioStart: 0, audioEnd: 1 }, { start: 2, end: 4, audioStart: 1, audioEnd: 2 },
    { start: 4, end: 5, audioStart: 2, audioEnd: 3 }]);
});

test('greedy selection suppresses ids and keeps the first maximum', () => {
  const suppress = lfm3SuppressMask(assets.suppressIds, 128000);
  const logits = new Float32Array(128000).fill(-1);
  logits[assets.suppressIds[0]] = 100;
  logits[17] = 5; logits[42] = 5;
  assert.equal(lfm3GreedyToken(logits, suppress), 17);
  logits[99] = Number.NaN;
  assert.equal(lfm3GreedyToken(logits, suppress), 99);
  assert.throws(() => lfm3GreedyToken(new Float32Array(2), new Uint8Array([1, 1])));
});

test('text assets are validated', () => {
  assert.equal(assets.prompt.audioToken, 125031);
  assert.deepEqual(assets.stopIds, [124900, 125014]);
  assert.throws(() => parseLfm3TextAssets({ ...rawAssets, schema: 'other' }));
  assert.throws(() => parseLfm3TextAssets({ ...rawAssets, stopIds: [] }));
  assert.throws(() => parseLfm3TextAssets({ ...rawAssets, suppressIds: [1.5] }));
});

test('text decoder declarations: an LLM-only encoder and whole-row limit are optional, bundled and bounded', () => {
  const llm = { precision: 'q8f16', textAssets: 'lfm3/lfm3-text.json', vocab: 'lfm3/lfm3-vocab.bin', graph: 'lfm3/decoder_q8f16.onnx',
    requiredBufferBytes: 262144000, externalData: [{ path: 'decoder_q8f16.onnx_data', file: 'lfm3/decoder_q8f16.onnx_data' }],
    staticKv: { maxPositions: 4096, localWindow: 256 } };
  const base = new Set([llm.textAssets, llm.vocab, llm.graph, llm.externalData[0]!.file]);
  const encoder = { patch: LFM3_LLM_ENCODER_PATCH_PATH, patchIndex: LFM3_LLM_ENCODER_PATCH_INDEX_PATH, sidecar: LFM3_LLM_ENCODER_SIDECAR_PATH };
  const withEncoder = new Set([...base, ...Object.values(encoder)]);
  const parse = (extra: Record<string, unknown>, files = withEncoder) =>
    parseLfm3TextDecoderDeclaration({ schema: 'babel-lfm3-text-decoder-v1', default: 'llm', llm: { ...llm, ...extra } }, files);
  // Released declarations without the new fields keep the shared encoder and 20 s pieces.
  const released = parse({}, base);
  assert.equal(released.encoder, undefined);
  assert.equal(released.wholeRowMaxSeconds, undefined);
  assert.deepEqual(parse({ encoder, wholeRowMaxSeconds: 190 }).encoder, encoder);
  assert.equal(parse({ encoder, wholeRowMaxSeconds: 190 }).wholeRowMaxSeconds, 190);
  assert.throws(() => parse({ encoder }, base), /names files missing/);
  assert.throws(() => parse({ encoder: { ...encoder, patch: 'e2e/e2e-tag.fp16.onnx' } }));
  assert.throws(() => parse({ encoder: { graph: 'e2e/llm-encoder.fp16.onnx', sidecar: LFM3_LLM_ENCODER_SIDECAR_PATH } }));
  for (const wholeRowMaxSeconds of [20, 191, '60', Number.NaN]) assert.throws(() => parse({ encoder, wholeRowMaxSeconds }));
});

test('a CTC hint sits between the audio and the end of the user turn, as the HF chat template renders a text item', () => {
  const { prefix, audioToken, suffix } = assets.prompt, hint = [7, 8, 9];
  // Without a hint the prompt is the released one.
  assert.deepEqual(lfm3PromptIds(assets, 3, []), lfm3PromptIds(assets, 3));
  assert.deepEqual(lfm3PromptIds(assets, 3, hint), [...prefix, audioToken, audioToken, audioToken, ...hint, ...suffix]);
  // Audio rows stay with their placeholders when the hint pushes the prompt over a prefill run.
  const chunks = lfm3PrefillChunks(lfm3PromptIds(assets, 6, hint), audioToken, prefix.length + 4);
  assert.deepEqual(chunks.map(chunk => chunk.audioEnd - chunk.audioStart), [4, 2]);
  assert.throws(() => lfm3PromptIds(assets, 3, [audioToken]), RangeError);
  assert.throws(() => lfm3PromptIds(assets, 3, [1.5]), RangeError);
  // The text is the CTC text in NFKC with single spaces; no CTC text, no hint.
  assert.equal(lfm3CtcHintText('Черновик: ', '  Да,\u00a0 ну  ｆｕｌｌ [смешок]\n'), 'Черновик: Да, ну full [смешок]');
  assert.equal(lfm3CtcHintText('Черновик: ', ' \n'), '');
});

test('text decoder declarations: a CTC hint needs a label and the speculative merge table', () => {
  const llm = { precision: 'q4f16-q8head', textAssets: 'lfm3/lfm3-text.json', vocab: 'lfm3/lfm3-vocab.bin', graph: 'lfm3/decoder_q8f16.onnx',
    requiredBufferBytes: 1, externalData: [{ path: 'decoder_q8f16.onnx_data', file: 'lfm3/decoder_q8f16.onnx_data' }],
    staticKv: { maxPositions: 8192, localWindow: 256 } };
  const files = new Set([llm.textAssets, llm.vocab, llm.graph, llm.externalData[0]!.file, LFM3_MERGES_PATH]);
  const speculative = { merges: LFM3_MERGES_PATH, maxDraftTokens: 2, maxRunTokens: 3 };
  const parse = (extra: Record<string, unknown>) =>
    parseLfm3TextDecoderDeclaration({ schema: 'babel-lfm3-text-decoder-v1', default: 'llm', llm: { ...llm, ...extra } }, files);
  assert.equal(parse({ speculative }).ctcHint, undefined);
  assert.deepEqual(parse({ speculative, ctcHint: { label: 'Черновик: ' } }).ctcHint, { label: 'Черновик: ' });
  assert.throws(() => parse({ ctcHint: { label: 'Черновик: ' } }), /unsupported/);
  for (const ctcHint of [{}, { label: '' }, { label: 7 }, { label: 'x'.repeat(65) }, 'Черновик: ']) assert.throws(() => parse({ speculative, ctcHint }));
});

test('text decoder declarations: the static KV geometry is required and bounded', () => {
  const llm = { precision: 'q4f16-q8head', textAssets: 'lfm3/lfm3-text.json', vocab: 'lfm3/lfm3-vocab.bin', graph: 'lfm3/decoder_q8f16.onnx',
    requiredBufferBytes: 1, externalData: [{ path: 'decoder_q8f16.onnx_data', file: 'lfm3/decoder_q8f16.onnx_data' }] };
  const files = new Set([llm.textAssets, llm.vocab, llm.graph, llm.externalData[0]!.file]);
  const parse = (staticKv: unknown) =>
    parseLfm3TextDecoderDeclaration({ schema: 'babel-lfm3-text-decoder-v1', default: 'llm', llm: { ...llm, staticKv } }, files);
  assert.deepEqual(parse({ maxPositions: 4096, localWindow: 256 }).staticKv, { maxPositions: 4096, localWindow: 256 });
  assert.deepEqual(parse({ maxPositions: 256, localWindow: 256 }).staticKv, { maxPositions: 256, localWindow: 256 });
  // Graphs built before the static-KV runtime declare no geometry and cannot run on it.
  assert.throws(() => parse(undefined));
  for (const bad of [{ maxPositions: 255, localWindow: 128 }, { maxPositions: 16385, localWindow: 256 }, { maxPositions: 4096, localWindow: 0 },
    { maxPositions: 512, localWindow: 513 }, { maxPositions: 4096.5, localWindow: 256 }, { maxPositions: '4096', localWindow: 256 }, { maxPositions: 4096 }]) {
    assert.throws(() => parse(bad), JSON.stringify(bad));
  }
});

test('graph byte patches: ordered in-bounds ranges rebuild the result without touching their inputs', () => {
  const sha = (c: string) => c.repeat(64);
  const index = { schema: 'babel-graph-byte-patch-v1', baseSha256: sha('a'), baseBytes: 10, resultSha256: sha('b'), resultBytes: 10,
    patchBytes: 3, ranges: [[1, 2], [7, 1]] };
  const base = Uint8Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), patch = Uint8Array.from([11, 12, 17]);
  const parsed = parseLfm3GraphPatchIndex(index);
  assert.deepEqual([...new Uint8Array(applyLfm3GraphPatch(base.buffer, parsed, patch.buffer))], [0, 11, 12, 3, 4, 5, 6, 17, 8, 9]);
  assert.deepEqual([...base], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
  for (const bad of [{ ranges: [[1, 2], [2, 1]] }, { ranges: [[7, 1], [1, 2]] }, { ranges: [[1, 2], [9, 2]], patchBytes: 4 },
    { patchBytes: 4 }, { resultBytes: 11 }, { ranges: [] }, { baseSha256: 'x' }, { schema: 'other' }]) {
    assert.throws(() => parseLfm3GraphPatchIndex({ ...index, ...bad }), /graph patch/);
  }
  assert.throws(() => applyLfm3GraphPatch(base.buffer.slice(1), parsed, patch.buffer), /does not match/);
  assert.throws(() => applyLfm3GraphPatch(base.buffer, parsed, patch.buffer.slice(1)), /does not match/);
});
