import test from 'node:test';
import assert from 'node:assert/strict';
import { setImmediate } from 'node:timers/promises';
import { createInferenceRuntime } from '../src/runtime';
import type { InferenceBundleDescriptor, InferenceRuntimeDependencies } from '../src/host';
import { encodeEnhancementWav } from '@nominy/babel-inference-core/enhancement-dsp';
import type { L0TimingResponse } from '@nominy/babel-inference-core/contracts';

const release = { id: 'test-release', e2e: { checkpointSha256: 'c', graphSha256: 'g', sidecarSha256: 's' }, graphs: {}, resources: {} };
function dependencies(modelFiles: InferenceRuntimeDependencies['modelFiles']): InferenceRuntimeDependencies {
  return { release, modelFiles, getRuntimeBuildSha256: () => undefined, getApplicationSourceSha256: () => undefined,
    getOrtWasmPaths: () => '/ort/', getLfm3WasmPaths: () => '/lfm3/',
    createAsrFrontendWorker: () => { throw new Error('Cache/lifecycle checks must not allocate a frontend worker.'); } };
}
const descriptor = (identity: string): InferenceBundleDescriptor => ({ identity, files: [{ path: 'e2e/resource.json' }], verification: null });

test('separate runtime instances do not share cached model bytes', async () => {
  let readsA = 0, readsB = 0;
  const a = createInferenceRuntime(dependencies({ getDescriptor: async () => descriptor('a'),
    getFile: async () => { readsA++; return new Response(Uint8Array.of(7, 8)); } }));
  const b = createInferenceRuntime(dependencies({ getDescriptor: async () => descriptor('b'),
    getFile: async () => { readsB++; return new Response(Uint8Array.of(31, 32)); } }));
  try {
    assert.deepEqual(new Uint8Array(await a.testing.cachedArrayBuffer('e2e/resource.json')), Uint8Array.of(7, 8));
    assert.deepEqual(new Uint8Array(await b.testing.cachedArrayBuffer('e2e/resource.json')), Uint8Array.of(31, 32));
    assert.deepEqual(new Uint8Array(await a.testing.cachedArrayBuffer('e2e/resource.json')), Uint8Array.of(7, 8));
    assert.equal(readsA, 1); assert.equal(readsB, 1);
  } finally { await Promise.all([a.dispose(), b.dispose()]); }
});

test('a bundle-generation change invalidates only its owning runtime cache', async () => {
  let generation = 'first', value = 7, readsA = 0, readsB = 0;
  const a = createInferenceRuntime(dependencies({ getDescriptor: async () => descriptor(generation),
    getFile: async () => { readsA++; return new Response(Uint8Array.of(value)); } }));
  const b = createInferenceRuntime(dependencies({ getDescriptor: async () => descriptor('unchanged'),
    getFile: async () => { readsB++; return new Response(Uint8Array.of(63)); } }));
  try {
    await Promise.all([a.testing.ensureCurrentBundle(), b.testing.ensureCurrentBundle()]);
    assert.deepEqual(new Uint8Array(await a.testing.cachedArrayBuffer('e2e/resource.json')), Uint8Array.of(7));
    assert.deepEqual(new Uint8Array(await b.testing.cachedArrayBuffer('e2e/resource.json')), Uint8Array.of(63));
    generation = 'second'; value = 19;
    await a.testing.ensureCurrentBundle();
    assert.deepEqual(new Uint8Array(await a.testing.cachedArrayBuffer('e2e/resource.json')), Uint8Array.of(19));
    assert.deepEqual(new Uint8Array(await b.testing.cachedArrayBuffer('e2e/resource.json')), Uint8Array.of(63));
    assert.equal(readsA, 2); assert.equal(readsB, 1);
  } finally { await Promise.all([a.dispose(), b.dispose()]); }
});

test('dispose drains admitted inference and refuses later work without progress or storage access', { timeout: 5000 }, async () => {
  const started = Promise.withResolvers<void>(), pending = Promise.withResolvers<InferenceBundleDescriptor | null>();
  let descriptorReads = 0, disposed = false, progress = 0;
  const runtime = createInferenceRuntime(dependencies({
    getDescriptor: async () => { descriptorReads++; started.resolve(); return pending.promise; },
    getFile: async () => { throw new Error('Missing models must fail before file access.'); }
  }));
  const wav = encodeEnhancementWav(new Float32Array(400), 16000, 400);
  const flight = runtime.transcribe(new Blob([wav], { type: 'audio/wav' })).then(() => null, error => error);
  await started.promise;
  const stopping = runtime.dispose().then(() => { disposed = true; });
  await setImmediate();
  assert.equal(disposed, false, 'the admitted request still owns its resources');
  await assert.rejects(runtime.generateTiming('later', () => [], { onQueueStatus: () => { progress++; }, onInferenceProgress: () => { progress++; } }));
  assert.equal(progress, 0); assert.equal(descriptorReads, 1);
  pending.resolve(null);
  assert.ok(await flight instanceof Error);
  await stopping;
  assert.equal(disposed, true);
  await runtime.dispose();
  assert.equal(descriptorReads, 1);
});

test('dispose drains admitted metadata and render operations', { timeout: 5000 }, async () => {
  const timing: L0TimingResponse = { taskId: 'task', tracks: [], models: {}, summary: {} };
  const row = { rowId: 'row', speakerKey: 'speaker', startSeconds: 0, endSeconds: 1 };
  const calls: Array<[string, (runtime: ReturnType<typeof createInferenceRuntime>) => Promise<unknown>]> = [
    ['resolveDraftTextMode', runtime => runtime.resolveDraftTextMode()],
    ['isTimingCurrent', runtime => runtime.isTimingCurrent(timing)],
    ['isDraftTextCurrent', runtime => runtime.isDraftTextCurrent(timing)],
    ['renderSegment', runtime => runtime.renderSegment('task', row)],
    ['renderDraft', runtime => runtime.renderDraft(timing)]
  ];
  for (const [name, call] of calls) {
    const started = Promise.withResolvers<void>(), pending = Promise.withResolvers<InferenceBundleDescriptor | null>();
    let disposed = false;
    const runtime = createInferenceRuntime(dependencies({
      getDescriptor: async () => { started.resolve(); return pending.promise; },
      getFile: async () => { throw new Error('Missing models must fail before file access.'); }
    }));
    const flight = call(runtime).then(() => null, error => error);
    await started.promise;
    const stopping = runtime.dispose().then(() => { disposed = true; });
    try {
      await setImmediate();
      assert.equal(disposed, false, `${name} still owns its admitted resource operation`);
    } finally {
      pending.resolve(null);
      assert.ok(await flight instanceof Error);
      await stopping;
    }
    assert.equal(disposed, true);
  }
});

test('disposed runtime rejects all public resource operations before consulting its store', async () => {
  let reads = 0;
  const runtime = createInferenceRuntime(dependencies({ getDescriptor: async () => { reads++; return null; }, getFile: async () => { reads++; return null; } }));
  await runtime.dispose();
  const timing: L0TimingResponse = { taskId: 'task', tracks: [], models: {}, summary: {} };
  const row = { rowId: 'row', speakerKey: 'speaker', startSeconds: 0, endSeconds: 1 };
  const calls = [() => runtime.transcribe(new Blob(['audio'])), () => runtime.generateTiming('task', () => []),
    () => runtime.generateDraftText('task', null), () => runtime.resolveDraftTextMode(),
    () => runtime.isTimingCurrent(timing), () => runtime.isDraftTextCurrent(timing),
    () => runtime.renderSegment('task', row), () => runtime.renderDraft(timing)];
  for (const call of calls) await assert.rejects(call());
  assert.equal(reads, 0);
});

test('cached draft text is keyed on the 3+ lane peer rule: silent→silent hits, silent→loudest misses, 1–2 lanes ignore it', async () => {
  const runtime = createInferenceRuntime(dependencies({ getDescriptor: async () => descriptor('bundle'),
    getFile: async () => null }));
  try {
    await runtime.testing.ensureCurrentBundle();
    const timing = (lanes: number, multiPeer?: 'silent'): L0TimingResponse => ({ taskId: 'task',
      tracks: Array.from({ length: lanes }, (_, index) => ({ lane: `lane-${index}`, tokens: [], segments: [], pcmSha256: 'a'.repeat(64), sampleRate: 16000 })),
      summary: {}, models: multiPeer ? { multiPeer } : {} });
    const silent = timing(3, 'silent');
    runtime.testing.draftTextCache.set('task', { identity: 'bundle', timing: silent, lanes: new Map(), multiPeer: 'silent' });
    assert.equal(await runtime.generateDraftText('task', null, 'bundle', undefined, undefined, { multiPeer: 'silent' }), silent);
    // Another rule misses the cache: with no audio and no models it cannot be produced, so it fails instead of reusing.
    await assert.rejects(runtime.generateDraftText('task', null, 'bundle', undefined, undefined, { multiPeer: 'loudest' }));
    const pair = timing(2);
    runtime.testing.draftTextCache.set('task', { identity: 'bundle', timing: pair, lanes: new Map() });
    assert.equal(await runtime.generateDraftText('task', null, 'bundle', undefined, undefined, { multiPeer: 'loudest' }), pair);
  } finally { await runtime.dispose(); }
});
