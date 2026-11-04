// Offline benchmark only: source imports deliberately bypass any dist build.
import * as ort from '@nominy/babel-ort-webgpu/runtime';
import { LOCAL_NEURAL_SESSION_POLICY } from '@nominy/babel-ort-webgpu/placement';
import { LFM3_HIDDEN_SIZE } from '../packages/babel-lfm3/src/helpers';
import { createLfm3Decoder } from '../packages/babel-lfm3/src/runtime';
import { adapterInfo, download } from '../packages/babel-lfm3/bench/lfm3-parity/page-common';

async function post(url: string, value: unknown) {
  const response = await fetch(url, { method: 'POST', body: JSON.stringify(value) });
  const body = await response.text();
  if (!response.ok) throw new Error(`${url}: ${response.status} ${body}`);
}
const event = (type: string, fields: Record<string, unknown> = {}) => post('/event', { type, ...fields });
const controller = new AbortController();
const poll = setInterval(() => {
  void fetch('/control').then(response => response.json()).then(({ stop }) => {
    if (stop) controller.abort(new DOMException('STOP requested', 'AbortError'));
  }).catch(() => controller.abort());
}, 250);
const checkStop = () => controller.signal.throwIfAborted();

function embeddingError(actual: Float32Array, expected: Float32Array) {
  if (actual.length !== expected.length || actual.length % LFM3_HIDDEN_SIZE) throw new Error('Embedding shape differs');
  let maxAbs = 0, sumAbs = 0, minRowCosine = 1;
  for (let row = 0; row < actual.length; row += LFM3_HIDDEN_SIZE) {
    let dot = 0, a2 = 0, b2 = 0;
    for (let i = row; i < row + LFM3_HIDDEN_SIZE; i++) {
      const a = actual[i], b = expected[i];
      if (!Number.isFinite(a) || !Number.isFinite(b)) throw new Error('Nonfinite embedding');
      const delta = Math.abs(a - b);
      maxAbs = Math.max(maxAbs, delta); sumAbs += delta;
      dot += a * b; a2 += a * a; b2 += b * b;
    }
    if (!(a2 > 0 && b2 > 0)) throw new Error('Zero embedding row');
    minRowCosine = Math.min(minRowCosine, dot / Math.sqrt(a2 * b2));
  }
  return { maxAbs, meanAbs: sumAbs / actual.length, minRowCosine };
}

try {
  const config = await (await fetch('/config.json')).json();
  await event('hardware', { adapter: await adapterInfo(), userAgent: navigator.userAgent });
  ort.env.wasm.wasmPaths = '/ort-jsep/';
  ort.env.wasm.numThreads = 1;
  checkStop();
  await event('phase', { phase: 'connector-loading', innerProgress: 'Local bytes; ORT session compilation is opaque' });
  const connector = await ort.InferenceSession.create(new Uint8Array(await download('/model/connector', 'connector')), {
    ...LOCAL_NEURAL_SESSION_POLICY
  });
  checkStop();
  await event('phase', { phase: 'decoder-loading', innerProgress: 'Local bytes; ORT session compilation is opaque' });
  const [textAssets, vocab, graph, ...data] = await Promise.all([
    download('/model/text', 'text assets'), download('/model/vocab', 'vocab'), download('/model/decoder', 'decoder graph'),
    ...config.externalData.map((file: { url: string; path: string }) => download(file.url, file.path))
  ]);
  checkStop();
  const decoder = await createLfm3Decoder({ textAssets, vocab, graph,
    externalData: config.externalData.map((file: { path: string }, index: number) => ({ path: file.path, data: data[index] }))
  }, { wasmPaths: '/ort/' });
  const prepared = new Map();
  for (const clip of config.clips) {
    checkStop();
    const features = new Uint16Array(await download(`/fixture/${clip.name}/features`, `features ${clip.name}`));
    const expected = new Float32Array(await download(`/fixture/${clip.name}/embeddings`, `reference ${clip.name}`));
    if (features.length !== 64 * clip.melFrames || expected.length !== clip.audioTokens * LFM3_HIDDEN_SIZE) throw new Error('Invalid fixture shape');
    prepared.set(clip.name, { features, expected });
  }
  try {
    for (const unit of config.units) {
      const control = await (await fetch('/control')).json();
      if (control.stop) controller.abort(new DOMException('STOP requested before unit admission', 'AbortError'));
      checkStop();
      const clip = config.clips.find((item: { name: string }) => item.name === unit.name);
      const { features, expected } = prepared.get(unit.name);
      await event('unit-start', { unit: unit.id, warmup: unit.warmup, clip: clip.name, maxTokens: decoder.maxNewTokens(clip.duration) });
      const feeds = {
        features: new ort.Tensor('float16', features, [1, 64, clip.melFrames]),
        feature_lengths: new ort.Tensor('int64', BigInt64Array.from([BigInt(clip.melFrames)]), [1]),
        audio_token_count: new ort.Tensor('int64', BigInt64Array.from([BigInt(clip.audioTokens)]), [1])
      };
      await event('phase', { unit: unit.id, phase: 'encoder', innerProgress: 'ORT connector.run is opaque' });
      const begin = performance.now();
      const outputs = await connector.run(feeds, ['audio_embeddings']);
      const embeddings = await outputs.audio_embeddings.getData() as Float32Array;
      outputs.audio_embeddings.dispose();
      const connectorMs = performance.now() - begin;
      for (const tensor of Object.values(feeds)) tensor.dispose();
      checkStop();
      await event('phase', { unit: unit.id, phase: 'prefill-decode', innerProgress: 'Prefill chunks opaque; generated tokens streamed' });
      let firstTokenMs: number | null = null, lastTokenMs: number | null = null;
      let pending = Promise.resolve();
      const generatedAt = performance.now();
      const result = await decoder.generate(embeddings, clip.duration, { signal: controller.signal, onToken: token => {
        lastTokenMs = performance.now() - generatedAt;
        firstTokenMs ??= lastTokenMs;
        // Capture each token immediately, serialize only the tiny progress requests.
        const fields = { unit: unit.id, index: token.index, elapsedMs: lastTokenMs };
        pending = pending.then(() => event('token', fields));
      } });
      // Inference timing excludes disk/network reporting, fixture loads and correctness computation.
      const generationMs = performance.now() - generatedAt;
      const embedding = embeddingError(embeddings, expected);
      await pending;
      checkStop();
      await post('/receipt', { unit: unit.id, name: clip.name, warmup: unit.warmup, ids: result.ids, text: result.text,
        stoppedBy: result.stoppedBy, stopId: result.stopId, embedding,
        timings: { connectorMs, generationMs, totalMs: connectorMs + generationMs, ...result.timings, firstTokenMs, lastTokenMs } });
    }
  } finally {
    await decoder.release();
    await connector.release();
  }
  await event('page-done');
} catch (error) {
  await event(controller.signal.aborted ? 'stopped' : 'page-failed', { error: String((error as Error)?.stack ?? error) }).catch(() => {});
} finally {
  clearInterval(poll);
}
